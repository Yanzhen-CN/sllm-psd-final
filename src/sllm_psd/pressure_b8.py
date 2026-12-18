"""Pressure feedback from completed work. The controller never sees trace phases."""
from collections import defaultdict, deque
from statistics import mean
from math import ceil
from .async_native_serving import XP, DS


def p90(values):
    return sorted(values)[ceil(.9 * len(values)) - 1]


class PressurePolicy:
    def __init__(self):
        self.mode = XP
        self.rounds = self.changed = self.retry = 0
        self.high = self.low = 0
        self.reference = defaultdict(lambda: deque(maxlen=32))
        self.samples = defaultdict(lambda: deque(maxlen=16))
        self.ratios = []
        self.last = {}
        self.start = {}
        self.bucket = {}
        self.ratio = None
        self.busy = False

    def observe(self, t):
        g, keys = t['group'], t['requests']
        end = t['finished']
        if t['phase'] == 'prepare':
            self.last[keys[0]] = end
            return
        if t['phase'] == 'propose':
            self.start[g] = t['started'], t['ordinary_mode_at_dispatch']
            ctx = max((e.get('context', 0) for e in t['result'].get('events', [])), default=0)
            self.bucket[g] = (len(keys), ctx // 256)
            return
        start, mode = self.start[g]
        b = self.bucket[g]
        progress = t['result']['progress']
        gaps = [end-self.last[k] for k in keys if progress[k]]
        for k in keys:
            if progress[k]:
                self.last[k] = end
        for k in t['result']['terminal']:
            self.last.pop(k, None)
        if g == 'ordinary':
            self.rounds += 1
            self.samples[g,mode,b].append((end-start, sum(progress.values())))
            return
        if not gaps or mode != t['ordinary_mode_at_dispatch']:
            return
        gap = p90(gaps)
        ref = self.reference[b]
        if mode == XP and (len(ref)<4 or (not self.high and gap <= 1.1*mean(ref))):
            ref.append(gap)
        if len(ref)<4:
            return
        self.samples[g,mode,b].append((gap, sum(progress.values())))
        self.ratios.append(gap/mean(ref))
        if len(self.ratios) == 4:
            self.ratio = p90(self.ratios)
            self.ratios.clear()
            self.high = self.high+1 if self.ratio>1.10 else 0
            self.low = self.low+1 if self.ratio<1.05 else 0

    def compare(self, group):
        b = self.bucket.get(group)
        x, d = (self.samples[group,m,b] for m in (XP,DS))
        if min(len(x),len(d))<3:
            return None
        if group == 'protected':
            return 1-mean(v for v,_ in d)/mean(v for v,_ in x)
        def rate(rows):
            return sum(n for _,n in rows)/sum(t for t,_ in rows)
        return rate(d)/rate(x) if rate(x) else None

    def choose(self, pressure):
        relief, retained = self.compare('protected'), self.compare('ordinary')
        age = self.rounds-self.changed
        reason = 'observe'
        if self.mode == XP:
            if pressure and self.busy and self.high>=2 and self.rounds>=max(8,self.retry):
                self.mode = DS
                self.changed = self.rounds
                for (_,m,_),v in self.samples.items():
                    if m == DS:
                        v.clear()
                reason = 'pressure_probe'
        elif (not pressure or (retained is not None and retained<.80)
              or (age>=4 and (self.low>=2 or age>=24 or relief is None or
                             retained is None or relief<=.02))):
            reason = ('no_demand' if not pressure else 'ordinary_guard' if retained is not None and retained<.80
                      else 'recovery' if self.low>=2 else 'refresh' if age>=24 else 'unproven_relief')
            self.mode = XP
            self.changed = self.rounds
            self.retry = self.rounds+8
            self.high = self.low = 0
            self.ratios.clear()
        else:
            reason = 'trial' if age<4 else 'measured_relief'
        return self.mode,dict(kind='pressure_v3', reason=reason, ordinary_rounds=self.rounds,
            gap_ratio=self.ratio, busy=self.busy, protected_relief=relief, ordinary_rate_retained=retained)
