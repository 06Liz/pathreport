import torch, h5py
from transformers import BioGptConfig, BioGptTokenizer
from histogpt.models import HistoGPTForCausalLM, PerceiverResamplerConfig
from histogpt.helpers.inference import generate

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1) 初始化模型并加载权重
model = HistoGPTForCausalLM(BioGptConfig(), PerceiverResamplerConfig()).to(device)
state = torch.load(r"weights\histogpt-1b-6k-pruned.pth", map_location=device)
model.load_state_dict(state, strict=True)

# 2) 准备 prompt 和图像特征
tok = BioGptTokenizer.from_pretrained("microsoft/biogpt")
prompt = torch.tensor(tok.encode("Final diagnosis:")).unsqueeze(0).to(device)

with h5py.File(r"features\25174he.h5", "r") as f:
    # feats = torch.tensor(f["feats"][:]).unsqueeze(0).to(device)  # [1, N, 768]
    feats = torch.tensor(f["features"][:]).unsqueeze(0).to(device)

# 3) 生成报告
out = generate(model=model, prompt=prompt, image=feats, length=256, top_k=40, top_p=0.95, temp=0.7, device=device)
print("\n=== REPORT ===\n", tok.decode(out[0, 1:]))
