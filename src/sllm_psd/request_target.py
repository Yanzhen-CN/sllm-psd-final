"""Per-request target-call routing without mutating a shared model forward."""
from contextlib import contextmanager


class RequestTarget:
    def __init__(self,target):
        self.target=target;self._paid=None

    def __getattr__(self,name):return getattr(self.target,name)

    def __call__(self,*args,**kwargs):
        if self._paid is None:return self.target(*args,**kwargs)
        state=self._paid;torch,expected,output=state['torch'],state['expected'],state['output']
        if state['calls']:raise ValueError('Native block consumed its private target result twice')
        ids=args[0] if args else kwargs.pop('input_ids',None)
        if len(args)>1 or ids is None or not torch.equal(ids,expected.input_ids):raise ValueError('Private target candidate mismatch')
        if set(kwargs)!={'position_ids','past_key_values','use_cache','output_hidden_states'}:raise ValueError('Unexpected private target options')
        if kwargs['past_key_values'] is not expected.cache or not kwargs['use_cache'] or not kwargs['output_hidden_states']:
            raise ValueError('Private target cache/options mismatch')
        if not torch.equal(kwargs['position_ids'],expected.position_ids) or output.past_key_values is not expected.cache:
            raise ValueError('Private target positions/output mismatch')
        state['calls']+=1
        return output

    def forward(self,*args,**kwargs):return self(*args,**kwargs)

    @contextmanager
    def precomputed(self,torch,expected,output):
        if self._paid is not None:raise ValueError('A request cannot install overlapping paid results')
        self._paid=dict(torch=torch,expected=expected,output=output,calls=0)
        try:
            yield
            if self._paid['calls']!=1:raise ValueError('Native request did not consume its private target result')
        finally:self._paid=None

    def bind(self,state):
        # Native loop locals are initialized from this private state dictionary.
        # Replace only the exact model alias, keeping every other operation and
        # tensor unchanged. Unsupported native signatures fail before execution.
        names=[name for name,value in state.items() if value is self.target or value is self]
        if not names:raise ValueError('Native state has no supported target model alias')
        for name in names:state[name]=self
