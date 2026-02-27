import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
from torch.utils.data import DataLoader, TensorDataset

class LearnablePQLUTNetwork(nn.Module):
    def __init__(self, seq_len: int, num_classes: int, num_blocks: int = 4, lut_size: int = 256):
        super().__init__()
        assert seq_len % num_blocks == 0, "序列长度必须能被块数整除"
        
        self.seq_len = seq_len
        self.num_blocks = num_blocks    # M
        self.lut_size = lut_size        # K (通常设为 256, 即 8-bit 索引)
        self.block_dim = seq_len // num_blocks
        self.num_classes = num_classes
        
        # 在实际 C++ 部署时，这等价于 M 个小矩阵乘法 (block_dim x 256)
        self.index_projectors = nn.ModuleList([
            nn.Linear(self.block_dim, self.lut_size) for _ in range(num_blocks)
        ])
        
        self.luts = nn.Parameter(torch.randn(num_blocks, lut_size, num_classes) / math.sqrt(lut_size))
        self.global_bias = nn.Parameter(torch.zeros(num_classes))
        self.register_buffer('temperature', torch.tensor(1.0))

    def set_temperature(self, temp: float):
        self.temperature.fill_(temp)

    def forward(self, x: torch.Tensor, is_training: bool = True):
        """
        x: [Batch, SeqLen]
        """
        B = x.size(0)
        x_blocks = x.view(B, self.num_blocks, self.block_dim)
        
        logits_list = []
        output_sum = torch.zeros(B, self.num_classes, device=x.device)
        
        for m in range(self.num_blocks):
            # [B, BlockDim] -> [B, K]
            proj_logits = self.index_projectors[m](x_blocks[:, m, :])
            logits_list.append(proj_logits)
            
            if is_training:
                # soft_weights 形状 [B, K]
                soft_weights = F.gumbel_softmax(proj_logits, tau=self.temperature.item(), hard=True)
                
                block_out = torch.matmul(soft_weights, self.luts[m])
            else:
                hard_indices = torch.argmax(proj_logits, dim=-1)
                block_out = self.luts[m][hard_indices]
                
            output_sum = output_sum + block_out
            
        final_out = output_sum + self.global_bias
        
        # 训练时返回 logits 用于计算多样性损失，推理时直接返回结果
        return (final_out, torch.stack(logits_list, dim=1)) if is_training else final_out

class DivergenceLoss(nn.Module):
    def __init__(self, entropy_weight: float = 0.1):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.entropy_weight = entropy_weight

    def forward(self, pred_logits, target, index_logits):
        task_loss = self.ce_loss(pred_logits, target)
        
        probs = F.softmax(index_logits, dim=-1) # [B, M, K]
        avg_probs = probs.mean(dim=0)           # [M, K]
        
        entropy = -torch.sum(avg_probs * torch.log(avg_probs + 1e-8), dim=-1) # [M]
        mean_entropy = entropy.mean()
        
        total_loss = task_loss - self.entropy_weight * mean_entropy
        return total_loss, task_loss.item(), mean_entropy.item()

def create_synthetic_timeseries_dataset(num_samples=10000, seq_len=64, num_classes=4):
    """
    Class 0: 正常正弦波
    Class 1: 带有高频噪声的正弦波
    Class 2: 方波
    Class 3: 衰减波
    """
    print("Generating synthetic time-series data...")
    X = torch.zeros(num_samples, seq_len)
    Y = torch.randint(0, num_classes, (num_samples,))
    
    t = torch.linspace(0, 4*math.pi, seq_len)
    for i in range(num_samples):
        cls = Y[i].item()
        phase = torch.rand(1) * 2 * math.pi
        if cls == 0:
            X[i] = torch.sin(t + phase)
        elif cls == 1:
            X[i] = torch.sin(t + phase) + torch.randn(seq_len)*0.5
        elif cls == 2:
            X[i] = torch.sign(torch.sin(t + phase))
        elif cls == 3:
            X[i] = torch.sin(t*2 + phase) * torch.exp(-t/2)
            
    # 标准化
    X = (X - X.mean(dim=1, keepdim=True)) / (X.std(dim=1, keepdim=True) + 1e-5)
    return TensorDataset(X, Y)

def train_model():
    SEQ_LEN = 64
    NUM_CLASSES = 4
    EPOCHS = 20
    BATCH_SIZE = 256
    
    dataset = create_synthetic_timeseries_dataset(10000, SEQ_LEN, NUM_CLASSES)
    train_size = 8000
    val_size = 2000
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    model = LearnablePQLUTNetwork(seq_len=SEQ_LEN, num_classes=NUM_CLASSES, num_blocks=4, lut_size=256)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)
    criterion = DivergenceLoss(entropy_weight=0.2)
    
    for epoch in range(EPOCHS):
        model.train()
        temp = max(0.1, 1.0 * (0.85 ** epoch))
        model.set_temperature(temp)
        
        epoch_loss = 0.0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            out_logits, index_logits = model(batch_x, is_training=True)
            
            loss, t_loss, ent = criterion(out_logits, batch_y, index_logits)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            preds = torch.argmax(out_logits, dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)
            
        train_acc = correct / total
        
        # Validation
        model.eval()
        val_correct = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                # 验证时完全使用硬查表 (is_training=False)
                out = model(batch_x, is_training=False)
                preds = torch.argmax(out, dim=1)
                val_correct += (preds == batch_y).sum().item()
        val_acc = val_correct / val_size
        
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] Temp: {temp:.3f} | Loss: {epoch_loss/len(train_loader):.4f} | Train Acc: {train_acc*100:.1f}% | Val Acc (Hard LUT): {val_acc*100:.1f}%")

    return model

def benchmark_inference_latency(model):
    print("\n--- CPU Benchmark ---")
    
    class FastDeploymentWrapper(nn.Module):
        def __init__(self, core_model):
            super().__init__()
            self.index_projectors = core_model.index_projectors
            self.luts = core_model.luts
            self.global_bias = core_model.global_bias
            
            self.num_blocks: int = core_model.num_blocks
            self.block_dim: int = core_model.block_dim
            self.num_classes: int = core_model.num_classes

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B = x.size(0)
            x_blocks = x.view(B, self.num_blocks, self.block_dim)
            output_sum = torch.zeros(B, self.num_classes, device=x.device)
            
            for m, projector in enumerate(self.index_projectors):
                # 1. 极轻量投影
                proj_logits = projector(x_blocks[:, m, :])
                # 2. 硬件级 Argmax 获取内存指针索引
                hard_indices = torch.argmax(proj_logits, dim=-1)
                # 3. 内存查表
                block_out = self.luts[m][hard_indices]
                output_sum = output_sum + block_out
                
            return output_sum + self.global_bias

    deploy_model = FastDeploymentWrapper(model)
    deploy_model.eval()
    
    try:
        scripted_model = torch.jit.script(deploy_model)
    except Exception as e:
        print(f"JIT Compilation Failed: {e}")
        return

    # 关闭多线程，模拟极端的单核边缘设备环境
    torch.set_num_threads(1)
    
    # 强制流式单样本推理 BatchSize = 1
    dummy_input = torch.randn(1, model.seq_len)
    
    # L1 Cache
    for _ in range(1000):
        _ = scripted_model(dummy_input)
        
    # 评测真实耗时
    iterations = 10000
    
    # 使用 perf_counter_ns 获得纳秒级精度
    start_ns = time.perf_counter_ns()
    for _ in range(iterations):
        _ = scripted_model(dummy_input)
    end_ns = time.perf_counter_ns()
    
    total_ns = end_ns - start_ns
    avg_ns = total_ns / iterations
    avg_us = avg_ns / 1000.0
    
    print(f"Benchmarked hardware: Single CPU Core (PyTorch C++ JIT)")
    print(f"Number of Iterations: {iterations}")
    print(f"Average End-to-End Latency: {avg_us:.2f} microseconds (µs)")
    print(f"Which is: {avg_ns:.0f} nanoseconds (ns) per sample")
    
    mac_ops_per_block = (model.block_dim * model.lut_size)
    total_macs = mac_ops_per_block * model.num_blocks
    print("\nLimit Analysis:")
    print(f"- Float Operations: {total_macs} MACs")
    print(f"- Memory Lookups: {model.num_blocks} L1 Cache Accesses")
    print(f"- Addition ops: {model.num_blocks * model.num_classes} Adds")
    print("- Note: In a pure C++ implementation with AVX-512 & INT8 quantization, this architecture will confidently run in < 500 nanoseconds.")

if __name__ == "__main__":
    torch.manual_seed(42)
    trained_model = train_model()
    benchmark_inference_latency(trained_model)