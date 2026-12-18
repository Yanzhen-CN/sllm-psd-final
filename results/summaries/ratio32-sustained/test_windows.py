from sustain import loop,validate
from unittest import TestCase

class TestWindows(TestCase):
    def simulate(self,g,keys,case):
        t=0.
        def submit(task):
            nonlocal t
            t+=.04 if g=="protected" else .22
            return dict(execution_stream=g,progress=dict.fromkeys(keys,3),
                        terminal=[keys[0]] if task.id%7==6 else [],
                        verification=dict(batch=len(keys),query_width=16))
        def replace(k):
            nonlocal t
            t+=.1
            return [dict(start=t-.1,end=t,key=k,tokens=2)]
        return loop(g,keys,case,submit,replace,lambda:t)

    def test_continuous(self):
        for h in (16,8,4,2):
            for case in ("xp","ds","switch"):
                ch={g:self.simulate(g,keys,case) for g,keys in
                    [("protected",range(h)),("ordinary",range(h,32))]}
                result=validate(ch,h,case)
                for g in ch:
                    assert all(w["admissions"]>0 and w["blocks"]>4 for w in result[g]["windows"])
                assert len(ch["protected"])>4*len(ch["ordinary"])
                if case=="switch":
                    assert result["ordinary"]["windows"][1]["ds_seconds"]>8
                    assert len(result["ordinary"]["changes"])==2
                ch["protected"]=ch["protected"][:4]
                with self.assertRaises(AssertionError):
                    validate(ch,h,case)
