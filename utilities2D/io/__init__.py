"""Input/output: seismic traces and SEP models."""
from .segy import SEGYTraceOutput
from .sep import SEPModel, SEPHeader, SEPBin, SEPBlock
from .sep_traces import SEPTraceOutput
from .traces import SeismicTraceOutput
