# MotionLock v0.6 (v4) — Monocular Whole-Body & Two-Hand 3D Whitebox Mathematical Specification

- **Implementation**: [`smpl_3d/colab_whitebox_v4_anny.py`](../smpl_3d/colab_whitebox_v4_anny.py) · [`smpl_3d/blender_studio_anny.py`](../smpl_3d/blender_studio_anny.py) · [`smpl_3d/test_whitebox_v4.py`](../smpl_3d/test_whitebox_v4.py)
- **Output Mesh License**: **100% Apache-2.0** (NAVER ANNY v0.6+ native `rig="anny", topology="anny"`, 104 bones, 13,718 vertices, 27,420 triangles; zero SMPL-X / MANO topology or parameters exported).

---

## 1. Gravity-World State & Camera Extrinsic Decoupling

Optimizing human motion directly in camera coordinates (`incam`) couples horizontal ground contact with camera pitch $\theta_{\text{pitch}} \neq 0$: whenever subject depth $Z_{\text{cam}}$ changes across walk-ins or shot cuts, the floor becomes a depth-sloped plane $Y_{\text{floor}}(Z_{\text{cam}}) = Y_0 + Z_{\text{cam}}\tan\theta_{\text{pitch}}$, causing either severe foot floating/penetration or forward spine hunching (`level_ground` pitch misattribution).

### 1.1 Exact Closed-Form GVHMR Global $\leftrightarrow$ Incam Rigid Identity
At frame $t \in \{0, \dots, T-1\}$, GVHMR's `smpl_params_global` and `smpl_params_incam` share identical local `body_pose` rotations and differ solely by a rigid world-to-camera transform $(R_{w\to c}(t), \mathbf{t}_{w\to c}(t))$ around the static root joint $\mathbf{J}_0^{\text{rest}} \in \mathbb{R}^3$:

$$R_{w\to c}(t) = R_{\text{go}}^{\text{incam}}(t)\,\big(R_{\text{go}}^{\text{global}}(t)\big)^\top \in SO(3)$$

$$\mathbf{t}_{w\to c}(t) = \big(\mathbf{J}_0^{\text{rest}} + \mathbf{t}^{\text{incam}}(t)\big) - R_{w\to c}(t)\,\big(\mathbf{J}_0^{\text{rest}} + \mathbf{t}^{\text{global}}(t)\big) \in \mathbb{R}^3$$

$$\mathbf{X}^{\text{incam}}(t) \equiv R_{w\to c}(t)\,\mathbf{X}^{\text{glob}}(t) + \mathbf{t}_{w\to c}(t)$$

### 1.2 Gravity-Aligned Blender Z-Up World Frame $\mathcal{W}$ & Time-Varying Pre-Grounding
GVHMR's `smpl_params_global` aligns $+Y_{\text{glob}}$ strictly against gravity. Define $M_0$ mapping $+Y_{\text{glob}} \mapsto +Z_{\mathcal{W}}$ ($\det M_0 = +1$) and a constant azimuth rotation $R_z(\psi_0)$ aligning the median camera viewing ray with Blender $+Y_{\mathcal{W}}$, yielding $M_{\mathcal{G}\to\mathcal{W}} = R_z(\psi_0)M_0 \in SO(3)$ (preserving $+Z_{\mathcal{W}}$ gravity alignment with zero spine tilt):

$$M_0 = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & -1 \\ 0 & 1 & 0 \end{bmatrix}$$

Let $z_{\text{shift}}(t) = z_0 + \Delta z_{\text{drift}}(t)$ be the vertical floor shift placing the horizontal studio floor at $Z_{\mathcal{W}} = 0$ (where $z_0$ is the 5th-percentile initial sole height, and $\Delta z_{\text{drift}}(t) \ge 0$ optionally pre-grounds off-screen GVHMR depth-drift when `ALLOW_AIRBORNE=0`). Shifting world root translation by $-z_{\text{shift}}(t)$ along $+Z_{\mathcal{W}}$ preserves **exact** 2D/3D camera projection on every frame via:

$$R_{c\leftarrow\mathcal{W}}^{(0)}(t) = R_{w\to c}(t)\,M_{\mathcal{G}\to\mathcal{W}}^\top, \qquad \mathbf{t}_{c\leftarrow\mathcal{W}}^{(0)}(t) = \mathbf{t}_{w\to c}(t) + R_{c\leftarrow\mathcal{W}}^{(0)}(t)\begin{bmatrix} 0 \\ 0 \\ z_{\text{shift}}(t) \end{bmatrix}$$

Camera extrinsics are smoothed piecewise across all auto-detected cut windows ($\|\Delta \mathbf{t}_{c\leftarrow\mathcal{W}}\|_2 > 0.30\text{m}$) with cubic Hermite cut bridges and zero horizon roll.

### 1.3 Exported Blender 4.2 World Camera Matrix
Converting OpenCV camera axes ($+X$ right, $+Y$ down, $+Z$ forward) to Blender local camera axes ($+X$ right, $+Y$ up, $-Z$ forward):

$$\mathbf{C}^{\mathcal{W}}(t) = -R_{c\leftarrow\mathcal{W}}(t)^\top \mathbf{t}_{c\leftarrow\mathcal{W}}(t), \qquad R_{\text{cam\_bl}}^{\mathcal{W}}(t) = R_{c\leftarrow\mathcal{W}}(t)^\top \begin{bmatrix} 1 & 0 & 0 \\ 0 & -1 & 0 \\ 0 & 0 & -1 \end{bmatrix}$$

---

## 2. Verified Kinematic & Vertex Index Tables

### 2.1 SMPL-X 55-Joint Hand Ordering vs. COCO-WholeBody 133-Keypoint Ordering
COCO-WholeBody orders hand fingers `Thumb -> Index -> Middle -> Ring -> Pinky`, whereas SMPL-X orders hand joints **`Index -> Middle -> Pinky -> Ring -> Thumb`**.

| Finger | Left SMPL-X Joints (MCP, PIP, DIP) | Left Tip Vertex ID | Left COCO-133 Indices | Right SMPL-X Joints (MCP, PIP, DIP) | Right Tip Vertex ID | Right COCO-133 Indices |
|---|---|---|---|---|---|---|
| **Wrist** | `20` | — | `91` | `21` | — | `112` |
| **Thumb** | `37, 38, 39` | `5361` | `92, 93, 94, 95` | `52, 53, 54` | `8095` | `113, 114, 115, 116` |
| **Index** | `25, 26, 27` | `4933` | `96, 97, 98, 99` | `40, 41, 42` | `7669` | `117, 118, 119, 120` |
| **Middle** | `28, 29, 30` | `5058` | `100, 101, 102, 103` | `43, 44, 45` | `7794` | `121, 122, 123, 124` |
| **Ring** | `34, 35, 36` | `5169` | `104, 105, 106, 107` | `49, 50, 51` | `7905` | `125, 126, 127, 128` |
| **Pinky** | `31, 32, 33` | `5286` | `108, 109, 110, 111` | `46, 47, 48` | `8022` | `129, 130, 131, 132` |

- **$O(1)$ LBS-Free Fingertip & Sole FK**: Each fingertip vertex (skinning weight $>0.95$ on its parent DIP joint $j_{\text{dip}}$) and each of the 6 sole contact vertices (`L_heel=8915` on `j=7`, `L_big_toe=5805` & `L_small_toe=5831` on `j=10`; `R_heel=8703` on `j=8`, `R_big_toe=8499` & `R_small_toe=8525` on `j=11`) is evaluated exactly via rigid bone offsets:
  $$\mathbf{p}_{v}(t) = \mathbf{G}_{\text{pos}}[j_p](t) + \mathbf{G}_{\text{rot}}[j_p](t)\,\big(\mathbf{v}_{\text{shaped}}[v] - \mathbf{J}_{\text{rest}}[j_p]\big)$$
- **Verified Palmar (Inner-Palm) Outward Unit Normals**:
  $$\mathbf{n}_L(t) = \frac{(\mathbf{J}_{31} - \mathbf{J}_{20}) \times (\mathbf{J}_{25} - \mathbf{J}_{20})}{\|(\mathbf{J}_{31} - \mathbf{J}_{20}) \times (\mathbf{J}_{25} - \mathbf{J}_{20})\|_2}, \qquad \mathbf{n}_R(t) = \frac{(\mathbf{J}_{40} - \mathbf{J}_{21}) \times (\mathbf{J}_{46} - \mathbf{J}_{21})}{\|(\mathbf{J}_{40} - \mathbf{J}_{21}) \times (\mathbf{J}_{46} - \mathbf{J}_{21})\|_2}$$
- **10-D Anatomical Hand PCA Subspace**: Rows `0..9` of `hands_componentsl/r` ($B_{L/R} \in \mathbb{R}^{10\times 45}$) centered around an extended dance hand baseline $0.22\boldsymbol{\mu}_{L/R}$:
  $$\boldsymbol{\theta}_{\text{hand}, L}(t) = 0.22\,\boldsymbol{\mu}_L + \mathbf{z}_L(t)\,B_L, \qquad \mathbf{z}_L(t) \in \mathbb{R}^{10}$$

---

## 3. 2D Keypoint Calibration, Robust Reprojection & Pop-Preserving Temporal Priors

1. **SimCC Quantile Sigmoid Calibration & Sliding-Window Foot Guard**:
   `rtmlib` SimCC peak responses span $[0, \sim 6.5]$ rather than $[0, 1]$. Using the clip's 90th-percentile body score $S_{90}^{\text{body}}$ and 85th-percentile hand score $S_{85}^{\text{hand}}$:
   - Body (`0..14`): $w_{t,j}^{\text{body}} = \mathbb{I}(s_{t,j} > 0.30 S_{90}^{\text{body}})\,\sigma\big((s_{t,j} - 0.42 S_{90}^{\text{body}})/(0.10 S_{90}^{\text{body}})\big)$
   - Feet (`15..22`): gated per-frame by a 5-frame sliding-window visibility mask (handling half-body crops at any point in the clip) plus a raised foreground-occlusion threshold $s_{t,j} > 0.55 S_{90}^{\text{body}}$ and $v_{t,j} < 0.96 H$.
   - Hands (`91..132`): $w_{t,j}^{\text{hand}} = \mathbb{I}(s_{t,j} > 0.28 S_{85}^{\text{hand}})\,\sigma\big((s_{t,j} - 0.42 S_{85}^{\text{hand}})/(0.12 S_{85}^{\text{hand}})\big)$.
2. **5-Frame Hampel MAD Outlier Gate + Zero-Phase One-Euro Filter**:
   Spikes exceeding $\max(\tau_{\min}, 3.5\,\text{MAD}_j)$ (`38 px` global body/wrist, `24 px` wrist-local fingers) are zeroed ($w_{t,j} \leftarrow 0$), linearly interpolated, and smoothed via a zero-phase One-Euro filter ($f_{\min}=1.8\text{Hz}, \beta=0.04$).
3. **Redescending Geman-McClure 2D Kernel**:
   $$\rho_{\text{GM}}(\mathbf{e};\,\sigma) = \frac{\|\mathbf{e}\|_2^2 / \sigma^2}{1 + \|\mathbf{e}\|_2^2 / \sigma^2}, \qquad \mathbf{e}_{t,j} = \frac{\hat{\mathbf{u}}_{t,j} - \mathbf{u}_{t,j}}{H}$$
4. **$SO(3)$ Geodesic Charbonnier Angular Acceleration + FPS-Scaled Anti-Teleport Barrier**:
   With $\boldsymbol{\omega}_{t,j} = \log_{SO(3)}(R_{t,j}^\top R_{t+1,j})$ and $\boldsymbol{\alpha}_{t,j} = \boldsymbol{\omega}_{t+1,j} - \boldsymbol{\omega}_{t,j}$ (zero first-order $\|\boldsymbol{\omega}\|_2^2$ penalty so high-amplitude reaches never shrink):
   $$\mathcal{L}_{\text{rot\_pop}} = \frac{1}{(T-2)J}\sum_{t,j}\lambda_j\left(\sqrt{\|\boldsymbol{\alpha}_{t,j}\|_2^2 + \epsilon^2} - \epsilon\right)$$
   paired with an FPS-scaled ($s_{\text{fps}} = 30 / \text{FPS}$) hinge-squared barrier (tight on torso/legs to block monocular depth flips, generous on elbows/wrists to preserve rapid dance pops and martial-arts strikes).

---

## 4. Physical Contact, Two-Hand Interaction & Flexion-Decoupled Knee Limits

1. **Soft Ground Contact & Zero-Velocity Foot-Pinning**:
   $$\mathcal{L}_{\text{ground}} = 400\,\frac{1}{6T}\sum_{t,k}[\max(0, -z_{t,k}^{\mathcal{W}})]^2 + 120\,\frac{1}{6T}\sum_{t,k} c_{t,k}(z_{t,k}^{\mathcal{W}})^2 + 160\,\frac{1}{T}\sum_t w_{\text{stance}}(t)\big(\text{softmin}_k(z_{t,k}^{\mathcal{W}}; \tau=0.005)\big)^2 + 150\,\frac{1}{6(T-1)}\sum_{t,k}\sqrt{c_{t,k}c_{t+1,k}}\|\mathbf{p}_{t+1,k}^{\mathcal{W}} - \mathbf{p}_{t,k}^{\mathcal{W}}\|_2^2$$
2. **Two-Hand Interaction Physics**:
   Gated by shoulder-width-normalized 2D palm proximity $g_{\text{inter}}(t) = \sigma\big((0.44 - d_{2D}^{\text{norm}}(t))/0.06\big)$:
   - **3D Tactile Proximity & Camera-Depth Coupling**: pulls 3D palm centers into $[2.4, 4.2]\text{cm}$ and $|Z_L^{\text{cam}} - Z_R^{\text{cam}}| \le 2.8\text{cm}$.
   - **Parallel Palm Plane Constraint**: minimizes $g_{\text{inter}}(t)\big(1 - (\mathbf{n}_L(t)\cdot\mathbf{n}_R(t))^2\big)$, seamlessly supporting both upright palm-to-palm rubbing ($\mathbf{n}_L \approx -\mathbf{n}_R$) and horizontal stacked palm wipes ($\mathbf{n}_L \approx +\mathbf{n}_R$).
   - **Multi-Sphere Collision SDF**: 11 spheres per hand + 4 chest/neck/head spheres prevent hand-hand and hand-body interpenetration.
3. **Flexion-Decoupled Rotation-Matrix Knee Anatomy Barrier**:
   For knee rotation $R_k = R_x(\theta_{\text{flex}})R_y(\psi_{\text{twist}})R_z(\gamma_{\text{valgus}})$, $R_{k,00} = \cos\psi_{\text{twist}}\cos\gamma_{\text{valgus}}$ is **100% invariant to flexion depth $\theta_{\text{flex}} \in [0^\circ, 150^\circ]$**, while $R_{k,21} = +\sin\theta_{\text{flex}}$:
   $$\mathcal{L}_{\text{knee}} = \text{mean}\Big([\max(0,\; -0.04 - R_{k,21})]^2 + [\max(0,\; 0.94 - R_{k,00})]^2\Big)$$

---

## 5. Exact Joint-Invariant 65/35 Forearm Swing-Twist & Projective ANNY Scaling

1. **65/35 Forearm Pronation-Supination Split**:
   Decomposing local wrist quaternion $q_{\text{wri}} = [q_w, \mathbf{q}_{xyz}]$ ($q_w \ge 0$) along the rest forearm unit axis $\mathbf{u} = \frac{\mathbf{J}_{\text{wri}}^{\text{rest}} - \mathbf{J}_{\text{elb}}^{\text{rest}}}{\|\mathbf{J}_{\text{wri}}^{\text{rest}} - \mathbf{J}_{\text{elb}}^{\text{rest}}\|_2}$ into partial twist $R_{\text{part}} = R_{\mathbf{u}}(0.65\,\theta_{\text{twist}})$:
   $$R_{\text{elb}}^{\text{new}} = R_{\text{elb}}\,R_{\text{part}}, \qquad R_{\text{wri}}^{\text{new}} = R_{\text{part}}^\top\,R_{\text{wri}}$$
   Since $R_{\text{part}}(\mathbf{J}_{\text{wri}}^{\text{rest}} - \mathbf{J}_{\text{elb}}^{\text{rest}}) \equiv \mathbf{J}_{\text{wri}}^{\text{rest}} - \mathbf{J}_{\text{elb}}^{\text{rest}}$ and $(R_{\text{elb}}R_{\text{part}})(R_{\text{part}}^\top R_{\text{wri}}) \equiv R_{\text{elb}}R_{\text{wri}}$, all 55 joint 3D positions and palm/finger world rotations remain **100% invariant** while distributing $65\%$ of axial twist across the forearm.
2. **Projectively Invariant Target-Phenotype ANNY Optimization**:
   Measuring the rest-height ratio $s_h = H_{\text{rest}}(\text{render\_pheno}) / H_{\text{rest}}(\text{locked\_pheno}})$ across any preset (`fitted`, `idol_slim`, `athletic_female`, `athletic_male`, `stylized_teen`) or custom slider override, scaling both $\tilde{\mathbf{V}}_{\text{tgt}}^{\mathcal{W}} = s_h \mathbf{V}_{\text{tgt}}^{\mathcal{W}}$ and $\tilde{\mathbf{t}}_{c\leftarrow\mathcal{W}}(t) = s_h \mathbf{t}_{c\leftarrow\mathcal{W}}(t)$ preserves identical 2D pixel projection while matching target limb proportions prior to joint 104-bone contact optimization on native Apache-2.0 ANNY (`13,718` vertices, `27,420` triangles).
