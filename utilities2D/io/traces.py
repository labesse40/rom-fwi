from .sep_traces import SEPTraceOutput
from .segy import SEGYTraceOutput


class SeismicTraceOutput:
    """
    Generic class for seismic traces output

    Attributes
    -----------
        data : array-like
            seismic traces to export
        format : str
            Output format \
            "SEP" or "SEGY"
    """
    def __init__(self, seismo, format, **kwargs):
        """
        Parameters
        -----------
            seismo : array-like
                Seismic traces to export
            format : str
                Output format \
                "SEP" or "SEGY"
        """
        self.data = seismo
        self.format = format


    def export(self, **kwargs):
        """
        Save the seismic traces in the requested format
        """
        if self.format.lower() == "sep":
            seismo_out = SEPTraceOutput(self.data, **kwargs)
            seismo_out.export(**kwargs)
        
        elif self.format.lower() == "segy":
            seismo_out = SEGYTraceOutput(self.data, **kwargs)
            seismo_out.export(**kwargs)
        
        else:
            raise TypeError("Unknown output format")
