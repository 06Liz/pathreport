import torch
from transformers import BioGptConfig, BioGptTokenizer
from histogpt.models import HistoGPTForCausalLM, PerceiverResamplerConfig
from histogpt.helpers.inference import generate
import h5py

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 1️⃣ 初始化模型
histogpt = HistoGPTForCausalLM(BioGptConfig(), PerceiverResamplerConfig()).to(device)

# 2️⃣ 加载权重
state_dict = torch.load("histogpt-1b-6k-pruned.pth", map_location=device)
histogpt.load_state_dict(state_dict, strict=True)

# 3️⃣ 准备 prompt 与图像特征
tokenizer = BioGptTokenizer.from_pretrained("microsoft/biogpt")
prompt = torch.tensor(tokenizer.encode("Final diagnosis:")).unsqueeze(0).to(device)

with h5py.File("sample_features.h5", "r") as f:
    feats = torch.tensor(f["feats"][:]).unsqueeze(0).to(device)

# 4️⃣ 生成报告文本
output = generate(
    model=histogpt,
    prompt=prompt,
    image=feats,
    length=256,
    top_k=40,
    top_p=0.95,
    temp=0.7,
    device=device,
)

decoded = tokenizer.decode(output[0, 1:])
print("\n🧾 Generated pathology report:")
print(decoded)
