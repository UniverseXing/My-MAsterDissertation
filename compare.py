import torch
import time

device = "cuda"

'''def benchmark(name, version):
    model = torch.hub.load('NVlabs/RADIO', 'radio_model', version=version)
    model = model.to(device).eval()
    
    total = sum(p.numel() for p in model.parameters())
    
    x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(3):
        with torch.no_grad():
            model(x)
    torch.cuda.synchronize()
    
    t = time.time()
    for _ in range(50):
        with torch.no_grad():
            model(x)
    torch.cuda.synchronize()
    ms = (time.time() - t) / 50 * 1000
    
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        model(x)
    mem_mb = torch.cuda.max_memory_allocated() / 1024**2
    
    print(f"{name}: params={total/1e6:.1f}M  latency={ms:.1f}ms  memory={mem_mb:.0f}MB")
    del model
    torch.cuda.empty_cache()

benchmark("RADIO v2.5-l", "radio_v2.5-l")
benchmark("C-RADIO v4-h", "c-radio_v4-h")
'''
def benchmark_dinov2(name, model_name):
    model = torch.hub.load('facebookresearch/dinov2', model_name)
    model = model.to(device).eval()
    total = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, 3, 224, 224, device=device)
    for _ in range(3):
        with torch.no_grad(): model(x)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(50):
        with torch.no_grad(): model(x)
    torch.cuda.synchronize()
    ms = (time.time() - t) / 50 * 1000
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = model.forward_features(x)
    mem_mb = torch.cuda.max_memory_allocated() / 1024**2
    patch = out['x_norm_patchtokens']
    cls   = out['x_norm_clstoken']
    print(f"{name}: params={total/1e6:.1f}M  latency={ms:.1f}ms  memory={mem_mb:.0f}MB  cls={cls.shape}  patch={patch.shape}")
    del model
    torch.cuda.empty_cache()

# benchmark_dinov2("DINOv2 ViT-L/14", "dinov2_vitl14")
benchmark_dinov2("DINOv2 ViT-S/14", "dinov2_vits14")  # 学生模型大小参考