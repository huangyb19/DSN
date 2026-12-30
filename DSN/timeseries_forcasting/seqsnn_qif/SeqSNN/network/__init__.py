from .base import NETWORKS

from .ann.tsrnn import TSRNN
from .ann.itransformer import ITransformer
from .ann.tcn2d import TemporalConvNet2D, TemporalBlock2D
from .ann.transformer_rpe import RelativeTSTransformer
from .ann.transformer_ape import TSTransformer
# from .ann.itransformer_dsn import ITransformer_DSN

from .snn.snn import TSSNN, TSSNN2D, ITSSNN2D
from .snn.spike_tcn import SpikeTemporalConvNet2D, SpikeTemporalBlock2D
from .snn.ispikformer import iSpikformer
from .snn.spikformer import Spikformer
from .snn.spikformer_CPG import SpikformerCPG
from .snn.spikernn import SpikeRNN, SpikeRNN2D
from .snn.ispikformer_gray import iSpikformer_Gray
# from .snn.spikformer_qif import Spikformer_q_if
# from .snn.sdt import SDT_V1
# from .snn.sdt_v2 import SDT_V2
# from .snn.spikformer_yulong import Spikformer_YL
from .snn.spikformer_dsn import Spikformer_DSN
from .snn.spikformer_rope import Spikformer_RoPE
from .snn.qkformer_gray import QKFormer_RoPE
from .snn.qkformer import QKFormer
from .snn.qkformer_cpg import QKFormer_CPG
from .snn.qkformer_log import QKFormer_Log
from .snn.spikformer_binary import Spikformer_Binary
from .snn.spikformer_not_xor import Spikformer_Not_Xor
from .snn.spikformer_log import Spikformer_Log
from .snn.spikformer_qkcpg import Spikformer_QKCPG
from .snn.spikformer_psn import Spikformer_PSN
from .snn.spikformer_sliding_psn import Spikformer_Sliding_PSN
from .snn.spikformer_complete_rpe import Spikformer_Complete_RPE
from .snn.spikingformer import Spikingformer
from .snn.spikingformer_xnor import Spikingformer_XNOR
from .snn.spikingformer_xnor_gray import Spikingformer_XNOR_Gray
from .snn.spikingformer_xnor_log import Spikingformer_XNOR_Log
# from .snn.sdt_dsn import SDT_DSN