# NeDO WebGPU Virtual Try-on / NeDO 网页虚拟试穿

**Live demo / 在线演示:** https://nedo-tryon.pages.dev

> **Credit / 致谢** — The cloth solver is **NeDO: Neural Deformable Optimizer** by Jingyu Zhou\*, Chenyang Zhou\*, Junjie Cao†, Miles Macklin, Anka He Chen† ([paper](https://zhoujingyu.com/nedo.pdf), [project page](https://zhoujingyu.com/nedo/), [upstream code](https://github.com/zhojyu/nedo)), released under the Apache License 2.0. This folder is an independent browser port of the *inference* path, made in a fork; it is not affiliated with or endorsed by the authors. The upstream `LICENSE` is kept unchanged at the repository root.
>
> 布料求解器来自 Zhou 等人的 **NeDO（神经可变形优化器）**，Apache-2.0 开源。本目录是在 fork 中独立完成的浏览器推理移植，与原作者无关联。仓库根目录的原始 `LICENSE` 保持不变。

## 中文说明

### 这是什么
把 NeDO 预训练的图神经网络（113,574 个参数，`checkpoints/2026-12-05.pt`）移植到 **WebGPU 计算着色器（WGSL）**，在浏览器里实时运行布料模拟，并用于珠宝 / 服装电商的 **虚拟试穿** 和 **场景带货**。

- **真正的 NeDO 推理**：每个时间步的结构与 `nedo/solver/solver.py` 相同：预测 → 迭代（物理能量梯度 → 学习型优化器给出更新方向和步长）→ 速度更新。网络、特征、log-scale 控制器与上游 `LearnedOptimizer.forward` 一一对应；能量梯度（拉伸、弯曲、人台接触、摩擦）照搬 `nedo/energy/kernels.py`。
- **数值验证**：
  - TypeScript 参考实现对比上游 PyTorch（CPU）前向结果：更新量误差 5e-9（相对 1e-6）。
  - 弹性梯度做了有限差分检查（相对误差 1e-9）。
  - WGSL 与 TypeScript 参考实现跑同一步，位置差小于 1e-6 m（`?selftest=1`）。
- **与上游的简化（如实说明）**：
  - 没有布料自碰撞（vertex–triangle / edge–edge）和 DAT 截断。
  - 防穿模改为：每次更新后把顶点推出人台的解析 SDF（round-cone 组合）。
  - 训练代码不在上游简化版里，这里也只做推理。

### 相比官方网页演示的改进
- Three.js PBR 渲染：真丝（各向异性 + sheen）、棉、丝绒三种面料，使用 ambientCG CC0 法线 / 粗糙度贴图。真丝围巾带程序化印花。
- 摄影棚环境光（RoomEnvironment）、聚光灯软阴影、展台。
- HUD 显示 FPS、每步耗时、每帧步数（自适应）、迭代次数、顶点数和实时比。
- 不支持 WebGPU 时会显示提示，并给出静态预览。
- 中英文界面，适配手机（底部抽屉面板）。

### 试穿应用
- 程序化人台（不使用任何版权角色），会在转台上左右转动。
- 服装可切换：丝巾、开襟披肩、A 字半身裙、丝巾+裙。面料和颜色也能切换（6 种颜色）。
- 珠宝联动：蓝宝石吊坠项链来自悉尼珠宝店的程序化模型，链条贴合在领口上，并作为碰撞体，围巾会压在链条上。
- 商品卡片显示示例价格，“查看商品”链接目前是占位 `#`。
- 拖拽模式：直接拖动布料即可拉扯，和官方演示一样。

### 运行
```bash
cd web
npm install
npm run dev            # http://localhost:5180
npm run build          # 输出 dist/
node scripts/test-reference.ts   # 网络对比 PyTorch、有限差分、CPU 掉落测试
npm run test:browser   # 无头 Chrome + SwiftShader WebGPU：GPU/CPU 自检 + 截图
python3 ../scripts/export_web_weights.py   # 从 checkpoint 重新导出权重（只需 CPU 版 PyTorch）
```
URL 参数：
- `?garment=scarf|cape|skirt|scarf%2Bskirt`、`&fabric=silk|cotton|velvet`、`&colour=burgundy`：选择服装、面料、颜色。
- `&iters=10`：每步迭代次数。
- `&q=low`：降低网格精度。
- `&lang=en`：英文界面。
- `&selftest=1`：运行 GPU/CPU 自检。
- `&nogpu=1`：模拟没有 WebGPU 的情况。

## English

### What it is
A browser port of NeDO **inference**. The pretrained 113,574-parameter graph network is exported from the Apache-2.0 checkpoint and runs in **WebGPU compute (WGSL)**. It drives a live virtual try-on for jewellery and fashion e-commerce.

- **Real NeDO inference, not a stand-in solver.** Each step follows `nedo/solver/solver.py`: prepare, then K iterations of physical-energy gradient → learned optimizer (direction head + log-scale controller), then the velocity update.
  - The features, `MeanGraphBlock` and heads match `nedo/nn/network.py`.
  - The stretching, bending, body contact and friction gradients are ported from `nedo/energy/kernels.py`.
- **Verified numerically:**
  - The TypeScript reference matches the upstream PyTorch forward pass (max update error 5e-9).
  - The elastic gradients pass a finite-difference check.
  - The WGSL solver matches the TypeScript reference to under 1e-6 m after a 10-iteration step (`?selftest=1`).
- **Simplifications vs upstream (stated plainly):**
  - No cloth self-contact and no DAT truncation.
  - Penetration-free contact with the mannequin comes from projecting each proposal out of its analytic SDF.
  - Inference only; upstream training code is not released.

### Improvements over the official web demo
- Three.js PBR fabrics: anisotropic sheen silk, cotton and velvet, using CC0 normal and roughness maps from ambientCG, plus a procedural silk-scarf print.
- A studio environment, soft spot-light shadows and a podium.
- A HUD showing FPS, ms per step, adaptive steps per frame, iterations, vertices and the realtime ratio.
- A clear fallback message and a static preview when WebGPU is missing.
- A zh/en UI and a mobile bottom-sheet layout.

### Try-on application
- A procedural mannequin (no copyrighted characters) turning on a turntable.
- A garment switcher: silk scarf, open cape, A-line skirt, or scarf + skirt. Fabric and colour switchers too.
- The sapphire pendant necklace from the Sydney jewellery store is fitted to the neckline and is also a collider, so the scarf drapes over the chain.
- A product card with sample prices and a placeholder `#` link.
- Pull mode: drag the cloth.

### Files
| Path | Purpose |
|---|---|
| `../scripts/export_web_weights.py` | Exports the checkpoint to `public/nedo-weights.bin/.json`, plus a PyTorch reference vector (CPU only) |
| `src/nedo-core.ts` | CPU reference: network forward, energies, solver step |
| `src/nedo-gpu.ts` | WGSL compute solver (9 kernels per step) |
| `src/body.ts` | Mannequin round-cone SDF, turntable motion |
| `src/garments.ts`, `src/mesh.ts` | Garment patterns, topology (dm⁻¹, hinges, graph CSR) |
| `src/jewelry.ts` | Necklace fitted to the body (from the store's procedural jewellery) |
| `src/main.ts` | Three.js scene, UI, interaction |
| `scripts/test-reference.ts`, `scripts/browser-test.mjs` | Tests |

### Known limitations / next steps
- **Missing upstream features:** add cloth self-collision (spatial hash) and DAT for layered garments (scarf over skirt, folds).
- **Rendering path:** rendering uses WebGLRenderer and reads positions back every frame. Moving to `WebGPURenderer` with a shared device would avoid the copy.
- **Speed:** the network runs one thread per vertex with weights in global memory. Tiling the 96×384 MLP through workgroup memory, or using f16, should give a 2–4× speed-up on phones.
- **Garments:** patterns are procedural. Upstream example garments (Dropbox `nedo-examples.zip`) were not used because no licence is stated for them.
