"""Same TR032 event-wait semantics for common-input MLP and Transformer."""
from tr032_adapter import *
from tr032_adapter import configure as legacy_configure

PARENTS={'mlp_event_wait':'mlp','transformer_event_wait':'transformer'}
MODELS=tuple(PARENTS)
FROZEN_TR032_MODELS=('graph_event_wait','graph_no_peer','transformer_no_explicit_graph')

def configure(device,model,seed):
 parent=PARENTS.get(model,model)
 args,policy,trainer,dims=legacy_configure(device,parent,seed)
 args.env_name='UbiSched3_TR033'
 if model in PARENTS:policy.layout.allow_event_wait=True
 return args,policy,trainer,dims
