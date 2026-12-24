# Project 1 — Hướng dẫn triển khai chi tiết

Hệ thống: **ARiADNE+ (global) → Sub-goal Splitter → REASAN nav (local) → REASAN filter (safety) →
REASAN loco → Go2**, chạy trong Isaac Sim. Sơ đồ: `docs/diagrams.drawio` (trang 1: block diagram,
trang 2: workflow).

> **Trạng thái (12/2026):** vòng kín chạy trong **Gazebo** (bước 12), đủ 48 run, tất cả đạt ER 0.95; kết quả ở
> `README.md`. Phần Isaac Sim (bước 7, 8, 10, 11) đã viết code nhưng **chưa chạy**, để làm hướng phát triển tiếp.
> Việc kế tiếp: chạy baseline utility frontier trong cùng stack Gazebo.

> **Chạy trên máy 5090: một lệnh `./run.sh`** (ở gốc `1_project/`). Script làm lần lượt
> setup → bước 2 → bước 3 → fine-tune (bước 6) → eval 2D → deploy (bước 10–11), bỏ qua bước đã có
> kết quả, dừng lại nếu gate của navigator (bước 3) trượt. Xem `README.md` mục "Run on the GPU
> machine" và `run.env.example`. Các mục dưới đây giải thích từng bước làm gì.

Mỗi bước có 4 phần: **Mục tiêu · Làm gì · Kiểm tra (gate) · Đầu ra**. Chỉ sang bước sau khi gate
của bước trước đã đạt. Các con số lấy từ code trong `1_project/`; chỗ nào cần xác nhận lại được
ghi rõ là **[cần kiểm tra]**.

| Bước | Việc | Chạy ở đâu | Ước lượng |
|---|---|---|---|
| 0 | Repo + môi trường | máy này / 5090 | 0.5 ngày |
| 1 | Smoke test REASAN Go2 | 5090 (Isaac Lab) | 0.5 ngày |
| 2 | Đo locomotion | 5090 (Isaac Lab) | 1 ngày |
| 3 | Đo navigator, fit outcome model | 5090 (Isaac Lab) | 3–4 ngày |
| 4 | Baseline explorer 2D | CPU | 2 ngày |
| 5 | Sửa môi trường 2D | CPU | 3 ngày |
| 6 | Fine-tune SAC + đánh giá 2D | 5090 | 2–3 ngày |
| 7 | Go2 trong vm_isaac (loco) | 5090 (Isaac Sim) | 3–4 ngày |
| 8 | sim_reasan cho Go2 (rays, nav, filter) | 5090 | 2–3 ngày |
| 9 | Sub-goal Splitter + Outcome Monitor | CPU / ROS2 | 3 ngày |
| 10 | Ghép vòng kín | 5090 | 3–5 ngày |
| 11 | Thí nghiệm + đóng gói | 5090 | 1 tuần |
| 12 | Vòng kín trong Gazebo (rl_sar Go2) | CPU | 2–3 ngày |

Bước 2–3 (GPU) và bước 4–5 (CPU) chạy song song được.

---

## Thông số tham chiếu (đọc từ code, dùng xuyên suốt)

**Nhịp thời gian:** physics `dt = 1/200` s; `decimation = 4`, nên **loco, filter và nav đều chạy
50 Hz**.

**Loco `loco_1`** (`go2_loco_env.py`)
- ONNX: vào `obs, h_in, c_in`, ra `actions, h_out, c_out`. LSTM 1 lớp, 256 chiều; **phải giữ
  h/c giữa các bước, reset về 0 khi reset**.
- Observation (45 chiều), đúng thứ tự:

  | Thành phần | Số chiều |
  |---|---|
  | `ang_vel_b × 0.25` | 3 |
  | `projected_gravity_b` | 3 |
  | `cmd_lin_xy × 2.0` | 2 |
  | `cmd_ang_z × 0.25` | 1 |
  | `joint_pos − default_joint_pos` | 12 |
  | `joint_vel × 0.05` | 12 |
  | `previous_action` (raw) | 12 |

- Action → khớp:
  1. `a' = 0.8·a + 0.2·a_prev`
  2. `a' × 0.25`
  3. **khớp hip × 0.5**
  4. `target = default + a'`
- PD lúc train (Isaac Lab): cfg ghi stiffness 25, nhưng `__init__` của cả 3 env (loco/filter/nav)
  **ghi đè thành stiffness = 35 × U(0.9, 1.1), damping = 0.5 × U(0.9, 1.1)**; motor là `RandomDCMotor`
  (effort 23.5, strength ×U(0.9, 1.1)). Node phần cứng dùng kp 32 / kd 1. **Trong sim dùng kp 35, kd 0.5.**
- **Thứ tự khớp:** policy dùng thứ tự của Isaac Lab (`FL_hip, FR_hip, RL_hip, RR_hip, …thigh…, …calf…`;
  xem `sim_joint_names` trong `locomotion_node.cpp` trong code phần cứng của REASAN (`REASAN/deployment/reasan/`)).
  Isaac Sim có thể xếp DOF khác, nên **luôn map theo tên khớp**.
- Giới hạn lệnh lúc train: |vx| ≤ 2.5, |vy| ≤ 1.5, |wz| ≤ 3.0 (sẽ đo lại ở bước 2).

**Nav `nav_1`** (`go2_nav_env.py`)
- ONNX: vào `proprio_obs, ray_obs, h_in, c_in`, ra `actions, h_out, c_out`.
- `proprio_obs` (11 chiều):

  | Thành phần | Số chiều |
  |---|---|
  | `ang_vel_b × 0.25` | 3 |
  | `projected_gravity_b` | 3 |
  | goal trong body frame xy (mét, không chuẩn hóa) | 2 |
  | action nav trước đó | 3 |

- `ray_obs`: 180 tia (360°), khoảng cách clip ở **3 m**.
- Output: (vx, vy, wz), kẹp trong ±[2.5, 1.5, 3.0].
- Lúc train: cfg ghi `episode_length_s = 10`, nhưng env dùng `_episode_length_sec = 15.0` cho
  time-out, nên **thực tế 15 s**. Goal theo curriculum từ **1–3 m** (level 0) tới **2.8–7.5 m**
  (level 9). Va chạm thân/đùi/cẳng chân → kết thúc episode.

**Filter `filter_1`** (`go2_filter_env.py`)
- ONNX giống nav.
- `proprio_obs` (12 chiều):

  | Thành phần | Số chiều |
  |---|---|
  | `ang_vel_b × 0.25` | 3 |
  | `projected_gravity_b` | 3 |
  | lệnh nav | 3 |
  | action filter trước đó | 3 |

- Thêm 180 tia. Output đi tới loco (loco tự nhân scale khi tạo observation).

**Cảm biến lúc train:**
- Tia "measure": gắn trên `base`, mẫu `Ray3D_3x180_Parallel` (3 lớp, cao 0.0 / 0.1 / 0.2 m).
- LiDAR Mid360 mô phỏng: offset `(0.249, 0, 0.135)` so với `base`.

**ARiADNE ROS planner** (`deployment/exploration_planner/src/rl_planner/rl_planner/rl_planner.py`)
- Nhận: `/projected_map` (OccupancyGrid), `/state_estimation` (Odometry).
- Phát: `/way_point` (PointStamped), cùng `/runtime`, `/node`, `/edge`, `/frontier` để hiển thị.
- `replanning_frequency = 2.5` Hz.
- Tham số deploy: NODE_RESOLUTION 2.0, SENSOR_RANGE 20, THR_NEXT_WAYPOINT 5.
- Tham số train (repo large-scale): NODE_RESOLUTION 4.0, SENSOR_RANGE 16.
- ⚠️ Xem bài học ở mục "Lỗi hay gặp" #1.

---

## Bước 0: Repo và môi trường

**Mục tiêu:** code có mặt trên máy 5090 và môi trường không xung đột với Project 2.

**Làm gì:**
1. Biến `1_project/` thành một git repo. **[ĐÃ XONG 2026-11-17; tag `baseline-upstream` = code upstream chưa sửa]**
   - `.git` upstream của `exploration/` đã chuyển sang
     `local_planner/_archive_upstream_git/` (không xóa); commit `94c7f375` ghi trong README.
   - `.gitignore` bỏ: scene USD, `*.pt`, `*.pth`, `*.h5`, `model/`, `train/`, `gifs/`, `results/`.
     File `.onnx` và config trong `logs/` vẫn được track (nhỏ). Checkpoint `.pt/.pth` copy sang
     máy 5090 riêng (rsync).
   - Repo chỉ nằm trên máy này (không có remote). Sang 5090: `git clone` qua ssh từ máy này.
2. Trên máy 5090:
   ```bash
   conda create -n env_p1 --clone isaac_lab
   conda activate env_p1
   cd 1_project/navigation
   pip install -e rsl_rl -e go2_lidar -e ray_predictor
   ```
   Dùng env riêng vì `rsl_rl` của Project 2 (bản G1) cùng tên package; cài chung sẽ ghi đè nhau.
3. Môi trường cho explorer 2D: torch + `pip install scikit-image matplotlib ray tensorboard`. Có
   thể dùng chung `env_p1`.

**Gate:** `python -c "import rsl_rl, go2_lidar; print(rsl_rl.__file__)"` trỏ vào
`1_project/navigation/rsl_rl`.

---

## Bước 1: Smoke test REASAN Go2 (Isaac Lab)

```bash
cd 1_project/navigation
python scripts/play_loco.py   --load_run loco_1
python scripts/play_filter.py --load_run filter_1 --with_dyn_obst --confirm
python scripts/play_nav.py    --load_run nav_1   --with_dyn_obst --confirm
```

**Gate:** cả ba chạy giống như trước đây trong `env_reasan`: loco bám lệnh ngẫu nhiên, filter né
vật cản động, nav đi tới goal.

**Nếu lỗi:** thường do API Isaac Lab 2.3.2 (`get_observations()` trả về TensorDict). Các bản vá đã
nằm trong `scripts/` và `rsl_rl/runners/`; xem `1_project/README.md` mục "Patches".

---

## Bước 2: Đo locomotion

**Mục tiêu:** biết loco *thực sự* bám lệnh tới đâu, để đặt giới hạn cho nav và splitter.

> **Trạng thái 2026-11-17:** script đã viết, **chưa chạy** (cần 5090):
> `cd navigation && python scripts/loco_check.py --load_run loco_1 --num_envs 64 --headless`
> → `results/loco_check.csv`, `results/loco_limits.yaml`. Giữa các lệnh có 2 s lệnh 0 để ổn định;
> tắt push và lực ngoài.

**Làm gì:** viết `navigation/scripts/loco_check.py` (dựa trên `play_loco.py`).
- Tắt việc lấy mẫu lệnh ngẫu nhiên: ghi đè `_reset_commands`, hoặc đặt khoảng resample rất lớn rồi
  gán `_cmd_lin_vel` / `_cmd_ang_vel` trực tiếp.
- Bộ lệnh, mỗi lệnh giữ 5 s, 64 env, địa hình phẳng và gồ ghề nhẹ:
  - tiến 0.5 / 1.0 / 1.5 / 2.0 m/s
  - ngang ±0.5 / ±1.0
  - xoay ±1.0 / ±2.0 rad/s
  - kết hợp (1.0, 0, 1.0)
  - dừng từ 1.5 m/s
- Đo trong 3 s cuối của mỗi lệnh:
  - sai số trung bình |v − v_cmd|
  - thời gian đạt 90% lệnh
  - quãng dừng
  - tỉ lệ ngã (base chạm đất hoặc nghiêng > 60°)

**Gate:** với dải lệnh dùng cho nav, sai số < 15% và không ngã.

**Đầu ra:** `results/loco_limits.yaml`, ví dụ:
```yaml
vx: [-1.0, 1.5]   # dải bám tốt (điền số đo thật)
vy: [-0.8, 0.8]
wz: [-2.0, 2.0]
stop_distance_from_1.5: 0.4
```

---

## Bước 3: Đo navigator và fit outcome model

**Mục tiêu:** có **`reliable_range`** và **mô hình kết quả** cho explorer.

> **Trạng thái 2026-11-17:** code đã viết, **chưa chạy trong Isaac** (cần 5090):
> - 3a: `go2_lidar/terrain/occupancy_terrain.py` (numpy, có test `tests/test_occupancy_terrain.py`) +
>   `occupancy_nav_generator.py` (lớp con `NavTerrainGenerator`: 33 crop 24.8 m, tường 1 m).
> - 3b: `python scripts/nav_eval.py --load_run nav_1 --num_envs 256 --n_runs 6000 --headless`
>   → `nav_runs.csv`, `nav_pairs.csv`, `nav_layout.npz`.
> - 3c: `python scripts/fit_outcome_model.py ../results/nav_runs.csv` → `outcome_model.json`
>   (định dạng của `nav_outcome.py`, dùng thẳng cho `NAV_OUTCOME_JSON`), `outcome_fit.png`,
>   `outcome_bins.csv`. Đã kiểm chứng trên dữ liệu giả: khôi phục đúng hệ số.
> - Đặc trưng khớp môi trường 2D: `d_path`, `min_clearance` (chặn trên 1.5 m), `|init_turn|`
>   (hướng goal so với thân lúc bắt đầu). Mặc định chỉ fit trên cặp nhìn thẳng (`los`), vì mỗi bước
>   của explorer là một cạnh thẳng không va chạm.
> - Chạy lần đầu nên thử `--num_envs 16 --n_runs 50` (không `--headless`) để xem tường và robot.

### 3a. Bản đồ trong nhà cho Isaac Lab
Viết `navigation/go2_lidar/go2_lidar/terrain/occupancy_terrain.py`:
- Đầu vào: PNG CogniPlan (`datasets/exploration_maps/maps_eval/room|tunnel|outdoor`, 250×250, ô 0.4 m).
  Bản đồ không nằm trong git; tải bằng `exploration/download_maps.sh` (`./run.sh setup` tự gọi).
  Chỉ dùng tập eval, **không dùng tập train**, để không rò dữ liệu sang bước 6.
- Cắt các vùng khoảng **25×25 m** có nhiều vùng trống.
- Mỗi ô vật cản dựng thành hộp cao 1.0 m (gộp các ô liền nhau thành ít mesh cho nhanh).
- Xuất thành sub-terrain cho `TerrainGeneratorCfg`, có `flat_patches` để đặt robot và goal.

### 3b. Script đánh giá `scripts/nav_eval.py`
- Dùng `go2_nav_env` ở chế độ play, terrain từ 3a, chuỗi nav_1 → filter_1 → loco_1 như lúc train.
- Lấy mẫu cặp (start, goal) trên vùng trống, khoảng cách đường thẳng 1–10 m. Tính đường A* trên
  lưới để có chiều dài đường đi.
- Chạy mỗi cặp với `T_max = 3 × (đường A* / 1.0 m/s) + 5 s`.
- Ghi mỗi lần chạy một dòng vào `results/nav_runs.csv`:
  ```
  map_id, d_euclid, d_path, min_clearance, max_turn_deg, n_turns, outcome, t_elapsed, n_contacts, fell
  ```
  - `min_clearance`: khoảng cách nhỏ nhất từ đường A* tới vật cản (distance transform).
  - `outcome` ∈ {reached (< 0.5 m), blocked (tiến < 0.2 m trong 4 s), timeout, fell}.
- Mỗi khoảng 1 m cần ít nhất vài trăm lần chạy.

### 3c. Phân tích và fit
- Vẽ P(reached) theo `d_euclid` và theo `d_path`.
  **`reliable_range` = khoảng cách lớn nhất mà P(reached) ≥ 0.9.** Dự kiến khoảng 4–6 m, vì goal
  lúc train tối đa 7.5 m và episode thực tế 15 s.
- Fit logistic regression (đúng dạng `nav_outcome.py` dùng):
  `P(reached) = σ(b0 + b_dist·d_path + b_clear·min(min_clearance, 1.5) + b_turn·|init_turn|)`.
  Thời gian: `t ≈ t0 + d_path / v_nom + |init_turn| / w_nom`. `min_clearance` đo tới **mép** ô vật cản.
- Lưu `results/outcome_model.json` (hệ số + dải đặc trưng hợp lệ).

**Gate:**
- Nếu ở 3–5 m P(reached) ≥ 0.9: **không cần train lại nav**.
- Nếu không: fine-tune `nav_1` trên các map ở 3a, dùng lại reward và curriculum của REASAN, với
  guidance Dijkstra trên lưới. Có thể cần tăng `episode_length_s` để goal xa hơn.

**Đầu ra:** `reliable_range`, `nav_runs.csv`, `outcome_model.json`.

---

## Bước 4: Baseline explorer 2D (chưa train gì)

**Mục tiêu:** có số liệu "trước" để so.

> **Trạng thái 2026-11-17:** code xong. Chạy:
> `cd exploration && python eval_driver.py` (env `ros2-torch`, CPU, ~2–3 h cho 150 map × 5 cách).
> Các cách: `drl` (argmax), `drl_sample`, `drl_guard` (argmax + chống lặp như `AVOID_OSCILLATION` của
> ROS planner), `nearest`, `utility`. Phát hiện: argmax có thể kẹt vòng A-B-A-B khi frontier còn lại ở
> xa hơn ~40 m (ngoài `UPDATING_MAP_SIZE/2`), ví dụ `tunnel_1` → dùng `drl_guard` làm số chính.
> Checkpoint: `model/pretrained/checkpoint.pth` (copy từ ROS planner, nạp khớp `PolicyNet`).
>
> **Kết quả (150 map eval, môi trường lý tưởng — luôn tới waypoint) — GATE ĐẠT:**
>
> | Cách | Hoàn thành | Quãng đường TB (m) | Tới 90% (m) | Tới 99% (m) |
> |---|---|---|---|---|
> | `drl` | 97.3% (kẹt 4 map) | 362 | 260 | 308 |
> | **`drl_guard`** | 100% | **322** | 261 | 310 |
> | `nearest` | 100% | 358 | 271 | 330 |
> | `utility` | 100% | 352 | **245** | **305** |
>
> ARiADNE+ có chống lặp đi ít hơn nearest ~10%. Utility tới 90% nhanh hơn — mốc cần vượt sau
> fine-tune. File: `results/explorer_baseline*.csv`, `results/explorer_baseline_coverage.png`.

**Làm gì** trong `exploration/`:
1. **Đọc bản đồ** (`env.py: import_ground_truth`): hiện chỉ đọc thư mục `maps` và luôn
   `block_reduce(…, 2)`.
   - Thêm tham số danh sách thư mục.
   - Với map CogniPlan (250×250), **bỏ `block_reduce`**.
   - Cả hai loại map dùng chung 208 để đánh dấu điểm xuất phát.
2. **Nạp checkpoint:** copy
   `deployment/exploration_planner/src/rl_planner/rl_planner/model/checkpoint.pth`
   vào `model/<FOLDER_NAME>/checkpoint.pth`. Kiến trúc `model.py` giống hệt (đã kiểm tra).
3. **Viết `eval_driver.py`** (repo chưa có):
   - Chạy 1 worker không train, chọn action theo **argmax** thay vì `torch.multinomial` trong
     `agent.select_next_waypoint`.
   - Chạy trên 150 map eval với seed cố định.
4. **Baseline cùng đồ thị, cùng cảm biến:**
   - *nearest frontier*: node hàng xóm nằm trên đường A* tới node có utility > 0 gần nhất.
   - *utility*: chọn theo `utility − λ·khoảng cách`.
   - Port từ script `compare_drl_frontier.py` thời CogniPlan, đổi import CogniPlan sang module của
     repo này.
5. **Chỉ số:** đường cong độ phủ theo quãng đường, quãng đường để đạt 90% / 99% độ phủ, tỉ lệ hoàn
   thành trong 128 bước.

**Gate:** số liệu của checkpoint gốc hợp lý: tốt hơn nearest-frontier về quãng đường, như trong
paper.

**Đầu ra:** `results/explorer_baseline.csv` + hình.

---

## Bước 5: Sửa môi trường 2D để "trung thực" với navigator

**Mục tiêu:** môi trường train phản ánh việc navigator có thể thất bại.

> **Trạng thái 2026-11-17:** code xong + 5 unit test qua:
> `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q`. Hệ số trong `nav_outcome.DEFAULT_COEFFS`
> là **giả định**; thay bằng `NAV_OUTCOME_JSON` sau Bước 3. Eval có outcome model:
> `python eval_driver.py --nav-outcome default` (hoặc đường dẫn json).

**Làm gì:**

1. **Bật/tắt bằng cờ** `NAV_OUTCOME_MODEL = True/False` trong `parameter.py`. Tắt thì hành vi y như
   bản gốc, nên vẫn so sánh được.

2. **Navigator trong `env.step(next_waypoint)`:**
   - Đặc trưng của đoạn đi (vị trí hiện tại → `next_waypoint`):
     - `d` = chiều dài
     - `min_clearance` = giá trị nhỏ nhất của distance transform trên ground truth dọc đoạn
       (`scipy.ndimage.distance_transform_edt` × `CELL_SIZE`)
     - `turn` = góc giữa hướng đi mới và hướng trước đó
   - `p = outcome_model(d, min_clearance, turn)`, rồi lấy mẫu `u ~ U(0,1)`.
   - **Reached** (`u < p`): đi như cũ; chi phí = thời gian dự đoán `t(d, turn)`.
   - **Blocked**: **robot ở lại node hiện tại**; chi phí = thời gian đi một phần rồi quay lại,
     khoảng `2·f·t` với `f ~ U(0.2, 0.8)`. Ghi cạnh `(cur, next)` vào bộ nhớ blocked.
     - Lý do không cho robot dừng giữa đường: `worker.py` và `node_manager` giả định robot luôn
       đứng ở một node (có assert kiểm tra). Ở lại node giữ nguyên các giả định đó.
   - Ghi thêm `self.failed_calls += 1`.

3. **Che cạnh** (`agent.get_observation`):
   - `current_edge` là danh sách chỉ số hàng xóm; `edge_padding_mask` = 1 nghĩa là bị che.
   - Với mỗi hàng xóm `j` mà cạnh `(cur, j)` đang bị blocked và còn hạn TTL (ví dụ 10 bước), đặt
     `edge_padding_mask[0, 0, pos(j)] = 1`. Pointer sẽ không chọn được nó.
   - Có thể đặt thêm `edge_mask` để attention bỏ qua cạnh đó.
   - Nếu **mọi** hàng xóm bị che: bỏ che tất cả, để không kẹt.
   - **Áp dụng y hệt cho critic** trong `ground_truth_node_manager.get_ground_truth_observation`.
     `worker.save_observation` có assert so `current_edge` của policy và critic. Che bằng
     padding mask không làm đổi `current_edge`, nên assert vẫn qua; nhưng phải che cùng các vị trí.

4. **Reward** (`env.calculate_reward`):
   - Giữ `−d/UPDATING_MAP_SIZE·5` và phần frontier mới quan sát. Khi bật outcome model, thay `d`
     bằng chi phí theo thời gian quy đổi (`t·v_nom`) để giữ cùng thang.
   - Thêm `−FAIL_PENALTY` (bắt đầu 0.5) cho mỗi lần blocked.
   - Giữ `+20` khi hoàn thành (trong `worker.py`).

5. **Log thêm:** `failed_calls` vào `perf_metrics` và tensorboard.

**Gate (unit test, không cần GPU):**
- Một map nhỏ, ép `p = 0` cho một cạnh: cạnh đó phải bị che ở bước sau, robot không bị đi qua nó,
  assert trong worker không lỗi.
- Ép `p = 1` ở mọi nơi: kết quả trùng với bản gốc khi cùng seed.

---

## Bước 6: Fine-tune SAC và đánh giá 2D

**Làm gì:** (không sửa `parameter.py`; cấu hình nằm ở `configs/finetune_navaware.json`)
```bash
cd exploration
mkdir -p model/finetune_navaware && cp model/pretrained/checkpoint.pth model/finetune_navaware/
# results/outcome_model.json phải có từ bước 3
EXPL_PARAMS=configs/finetune_navaware.json python driver.py
```
- Config đặt sẵn: `LOAD_MODEL`, `NAV_OUTCOME_MODEL` + `NAV_OUTCOME_JSON`, bản đồ dungeon + CogniPlan
  `maps_train` (**không** `maps_eval`), `NODE_PADDING_SIZE = 400` (map outdoor CogniPlan có > 360
  node; worker tự bỏ qua map vẫn quá lớn), 16 worker. **Giữ** `NODE_RESOLUTION 4.0`,
  `SENSOR_RANGE 16`, `LR 1e-5` như gốc.
- `EXPL_PARAMS` đọc qua biến môi trường nên tới được cả worker của Ray.
- Cần `ray` (đầy đủ) và `tensorboard`. Khoảng 8 GB VRAM, ~20 GB RAM.
- Theo dõi tensorboard: reward, `travel_dist`, `explored_rate`, `success_rate`, `Failed Nav Calls`,
  `Travel Time`, `log_alpha`. Dừng khi các chỉ số đi ngang (ước lượng 0.5–1 ngày).
- Pipeline đã chạy thử trên CPU với `configs/smoke_cpu.json` (vài episode, buffer nhỏ).
- Đánh giá lại bằng `eval_driver.py` trên 150 map eval, **bật outcome model cho tất cả**:
  - (a) checkpoint gốc
  - (b) checkpoint fine-tune
  - (c) nearest frontier
  - (d) utility frontier

**Gate:** (b) tốt hơn (a) ở `failed_calls` và quãng đường/thời gian để đạt 90% độ phủ, và không tệ
hơn ở tỉ lệ hoàn thành. Nếu không đạt:
- chỉnh `FAIL_PENALTY` và TTL
- kiểm tra outcome model có quá khắt khe không

**Đầu ra:** `model/finetune_navaware/checkpoint.pth` + bảng so sánh 2D.

---

## Bước 7: Đưa Go2 vào vm_isaac (locomotion)

> **Lưu ý repo:** `vm_isaac` là code nội bộ nên **không nằm trong git**. Phần Go2 mình thêm nằm ở
> `deployment/sim/` (file mới; `vm_isaac.patch` không nằm trong git, đi kèm `./run.sh pack`); `install.sh <vm_isaac>` cài vào (setup của
> `run.sh` tự gọi). `vm_isaac` đầy đủ được chép sang máy 5090 qua `./run.sh pack`.

> **Trạng thái 2026-11-17:** code xong, test bằng stub (chưa chạy trong Isaac Sim).
> - `vm_isaac/policies/platforms/go2/navigation/controllers/loco.py` → `Go2NavigationLocoPolicy` (đã đăng ký
>   trong `policies/__init__.py`, profile `("go2", "navigation")`), config `configs/go2/navigation.yaml`,
>   ONNX `policies/assets/go2/navigation/checkpoints/loco_1.onnx` (= `logs/.../loco_1/exported`).
> - Không dùng env.yaml của Isaac Lab: tự map khớp theo tên, PD **35 / 0.5**, effort 23.5, tư thế mặc
>   định từ `UNITREE_GO2_CFG`; lệnh kẹp ±[2.5, 1.5, 3.0] như go2_nav_env; giữ tư thế 100 bước đầu.
> - USD: `GO2_USD_PATH` > `vm_isaac/robots_usd/go2/go2.usd` > assets server
>   (`.../Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd`). Tìm articulation root tự động.
> - Test `vm_isaac/tests/test_go2_loco.py`: map khớp, obs 45, làm mượt + hip×0.5, **ONNX qua controller
>   = TorchScript `policy.pt` 20 bước liên tiếp (LSTM)**.
> - Chạy: `python main.py --set active.family=go2 --set active.version=navigation --set scene.usd_path=...`
>   rồi `ros2 topic pub -r 20 /cmd_vel ...` để thử.
> - Lưu ý: loco_1 chỉ được train với vx ≥ 0 (lấy trị tuyệt đối) → lệnh lùi nằm ngoài phân phối.

**Mục tiêu:** Go2 đi đúng lệnh `/cmd_vel` trong Isaac Sim, giống trong Isaac Lab.

**Làm gì** trong `deployment/sim/isaac_sim/` (vm_isaac):

1. **Robot USD:** dùng **đúng asset lúc train**, tức `UNITREE_GO2_CFG` của Isaac Lab (USD từ
   Nucleus). Tải về `robots_usd/go2/go2.usd` để chạy offline. **[cần kiểm tra]** đường dẫn trong
   `isaaclab_assets` của bản cài.
2. **Controller** `policies/platforms/go2/navigation/controllers/loco.py`, class
   `Go2NavigationLocoPolicy(PolicyController)`. Lấy cấu trúc từ
   `policies/platforms/g1/dofs29_fixed_hand/controllers/flat_terrain.py`:
   - Nạp `navigation/logs/rsl_rl/go2_lidar/loco_1/exported/policy.onnx` bằng
     `policies/shared/onnx.load_onnx_session`.
   - Giữ `h, c` (1×1×256), reset về 0 khi `initialize()` hoặc sau Stop→Play.
   - Mỗi 4 bước physics (50 Hz): dựng observation 45 chiều đúng như "Thông số tham chiếu", chạy
     ONNX, xử lý action (blend 0.8/0.2, ×0.25, hip ×0.5, + default), đặt position target.
   - **Map khớp theo tên** giữa thứ tự của policy và thứ tự DOF trong Isaac Sim.
   - Đặt PD **stiffness 35, damping 0.5** (giá trị env thực sự dùng lúc train) và effort 23.5.
   - Đọc lệnh từ `transport.read_cmd_vel()` (topic `/cmd_vel`) và kẹp theo `loco_limits.yaml`.
3. **Đăng ký:** trong `policies/__init__.py`, thêm vào `POLICY_CLASS_NAMES`,
   `ALLOWED_POLICIES_PER_VERSION[("go2","navigation")]` và `_MODULE_FOR`.
4. **Config** `configs/go2/navigation.yaml` (mẫu: `configs/g1/29dofs_fixed_hand.yaml`):
   - `robot.policy_class: Go2NavigationLocoPolicy`, `articulation_root/base_link: base`, vị trí ban đầu
     z ≈ 0.4.
   - LiDAR: `prim_path: /World/Go2/base/mid360_link`, offset `(0.249, 0, 0.135)` như lúc train,
     `config: Mid360`.
   - IMU trên `base`.
5. **Chạy:** `python main.py --set active.family=go2 --set active.version=navigation`. Lái bằng
   `teleop/keyboard_ctrl.py`.

**Gate:** chạy lại bộ lệnh cố định của bước 2 *trong vm_isaac*. Sai số bám lệnh chênh với Isaac Lab
không quá khoảng 10%, và không ngã. Nếu lệch nhiều, kiểm tra theo thứ tự:
1. thứ tự khớp
2. PD
3. scale observation
4. reset LSTM
5. dt / decimation

**Đầu ra:** Go2 đi được bằng `/cmd_vel` trong Isaac Sim.

---

## Bước 8: sim_reasan cho Go2 (rays, nav, filter)

> **Trạng thái 2026-11-17:** code xong, test phần thuần Python.
> - `sim_reasan/profiles.py` + cờ `--robot g1|go2` cho `ray_estimation_node`, `navigation_node`,
>   `filter_node`, `run_nodes.sh --robot=go2`. G1 giữ nguyên hành vi cũ.
> - Go2: frame `base`; vòng tia 0.0/0.1/0.2 m (dải −0.05..0.25 m); tia i hướng −180 + 2i° (bin căn
>   giữa tia); **khung yaw-only** (bỏ roll/pitch qua TF odom←base) như `attach_yaw_only` lúc train.
> - ONNX: `sim_reasan/checkpoints/go2/{nav_1,filter_1}.onnx` (bản export trong `logs/`; `filter_1.onnx`
>   của bản phần cứng khác md5 — không dùng).
> - Test `vm_isaac/tests/test_go2_navigation_rays.py`.

**Mục tiêu:** chuỗi nav → filter chạy dưới dạng node ROS2, giống trên phần cứng.

**Làm gì:** copy `sim_reasan/` thành `sim_reasan_go2/` (giữ bản G1 nguyên vẹn), rồi sửa:
1. **Frame:** `pelvis` → `base`.
2. **`ray_preprocess.py`:** rig đo của Go2:
   - 3 lớp ở độ cao 0.0 / 0.1 / 0.2 m so với `base`
   - lấy min theo lớp cho mỗi góc trong 180 góc
   - clip 3 m
   - **[cần kiểm tra]** đúng cách tạo `ray_obs` trong `go2_nav_env.py` (hàm augment ray obs): lấy
     min theo lớp, chuẩn hóa…
3. **Checkpoint:** `checkpoints/` ← ONNX `filter_1` và `nav_1` của Go2.
4. **Proprio:** nav 11 chiều, filter 12 chiều (bảng tham chiếu). Kẹp output ±[2.5, 1.5, 3.0] rồi
   kẹp tiếp theo `loco_limits.yaml`.
5. **Topic giữ nguyên:**
   - `/lidar/points` → `ray_estimation_node` → `/estimated_rays`
   - `/navigation_goal` (Point, **map frame**) + `/odom` + `/imu` → `navigation_node` →
     `/navigation_vel_cmd`
   - `filter_node` → `/cmd_vel` → loco trong vm_isaac
6. **Môi trường ROS:** làm theo `sim_reasan/README.md` (source ROS, prepend `LD_LIBRARY_PATH` của
   Isaac, nodes chạy bằng python3.10 hệ thống + onnxruntime).

**Gate:** dùng `goal_control.py --hold 3.0 0.0` trong scene có vật cản. Go2 tới goal (< 0.5 m), né
vật cản, không ngã. Thử thêm vài goal 1–5 m.

---

## Bước 9: Sub-goal Splitter và Outcome Monitor (2 node mới)

> **Trạng thái 2026-11-17:** code xong, gate chạy trên CPU với thế giới 2D giả.
> - Package ROS2 `deployment/interface/`: `subgoal_splitter_node`, `outcome_monitor_node`,
>   `launch/interface.launch.py`; phần lõi thuần Python (`grid_path.py`, `splitter_core.py`,
>   `monitor_core.py`) + 9 test (`test/test_interface_core.py`).
> - Topic thực tế: splitter → planner là **`/waypoint_outcome`** (gộp theo waypoint), monitor →
>   splitter là `/nav_outcome` (theo sub-goal). `/navigation_goal` là `geometry_msgs/Point` (frame
>   odom, đúng như node nav của REASAN). Giả định map ≡ odom trong sim.
> - Splitter: waypoint mới nằm trên đường đang đi → cắt ngắn; nối dài cùng hướng → nối thêm; cả hai
>   không đổi sub-goal đang đi (ARiADNE hay đổi qua lại giữa 2 node liên tiếp). Waypoint vừa thất bại
>   bị bỏ qua 10 lần gửi lại rồi mới thử lại (tránh kẹt).
> - Planner (`rl_planner.py`, `agent.py`): nhận `/waypoint_outcome`, che cạnh (gốc → waypoint, và
>   node gần robot → waypoint) trong `blocked_ttl_replans` lần replan, replan ngay. Thêm tham số
>   `utility_norm_range`, `model_file`; tính lại `UPDATING_MAP_SIZE` theo tham số ROS. Test:
>   `src/rl_planner/test/test_blocked_mask.py`.
> - `launch/exploration.launch.py`: octomap + planner **với tham số lúc train** (4.0 / 16 / 0.8 /
>   frontier 0.8 / chuẩn hóa utility theo 16) + interface. `enable_save_mode` bật (chống lặp).
> - Gate vòng kín không cần Isaac: `deployment/interface/test/fake_world.py` (robot điểm, quét tia,
>   `/clock` tăng tốc, `--block-prob` để giả BLOCKED).

### 9a. `subgoal_splitter_node`
- **Nhận:** `/way_point` (PointStamped, từ ARiADNE), `/projected_map`, `/state_estimation` hoặc
  `/odom`, `/nav_outcome`.
- **Xử lý:**
  1. Khi có waypoint mới: chạy A* trên lưới chiếm chỗ, đã **nới vật cản theo bán kính robot**
     (khoảng 0.35 m với Go2).
  2. Rút gọn đường, rồi cắt thành sub-goal:
     - cách nhau ≤ `0.8 × reliable_range`
     - và thêm một điểm cắt tại mỗi khúc quay > 60°
  3. Có thể tái dùng các hàm `_prune`, `_densify`, `_enforce_inflation`, `_ray_hits_obstacle` trong
     `path_interpolator.py` của pipeline CogniPlan_humble cũ.
- **Chống giật:** ARiADNE replan 2.5 lần/s và waypoint có thể đổi liên tục.
  - Waypoint mới cách waypoint cũ < 2 m: giữ nguyên chuỗi sub-goal.
  - Ngược lại: tính lại, nhưng **không bỏ sub-goal đang đi nếu robot đã đi được hơn một nửa**.
- **Phát:** `/navigation_goal` (sub-goal hiện tại, map frame), `/subgoal_path` (để xem trong RViz).
- Sub-goal hiện tại reached (theo `/nav_outcome`) → phát sub-goal kế.

### 9b. `outcome_monitor_node`
- **Nhận:** `/navigation_goal`, `/odom`, `/navigation_vel_cmd`, (tùy chọn) contact / fall.
- **Máy trạng thái** cho mỗi sub-goal:
  - **ACTIVE**
  - → **REACHED**: d < 0.5 m
  - → **BLOCKED**: tiến về goal < 0.2 m trong 4 s
  - → **TIMEOUT**: quá `3·d/v_nom + 5 s`
  - → **FELL**
- **Phát** `/nav_outcome` (theo sub-goal, `std_msgs/String` JSON):
  `{subgoal_id, goal, start, outcome, t, d_start, d_final, d_travelled}`.
- Splitter gộp lại theo waypoint và phát **`/waypoint_outcome`**:
  `{waypoint, edge_from, outcome, n_subgoals, subgoal_idx, path_mode}`.

### 9c. Sửa ARiADNE ROS planner
- Subscribe **`/waypoint_outcome`** (từ splitter, không phải `/nav_outcome`).
- Khi BLOCKED / TIMEOUT / FELL: thêm cạnh (node gốc của waypoint → waypoint, và node gần robot →
  waypoint) vào bộ nhớ blocked, TTL
  N lần replan. Che cạnh **giống bước 5** trong `agent.get_observation` của planner, rồi **replan
  ngay** (không đợi chu kỳ 2.5 Hz).
- Nạp checkpoint fine-tune từ bước 6. **Đồng bộ tham số với lúc train** (xem "Lỗi hay gặp" #1).

**Gate (không cần Isaac):** chạy với bag hoặc map giả và odom giả. Kiểm tra sub-goal được cắt đúng
khoảng cách; giả BLOCKED thì planner đổi waypoint.

---

## Bước 10: Ghép vòng kín trong Isaac Sim

**Bố trí terminal:**

| # | Chạy |
|---|---|
| 1 | vm_isaac: `python main.py --set active.family=go2 --set active.version=navigation --set scene.usd_path=<scene>` |
| 2 | `vm_isaac/sim_reasan/run_nodes.sh --robot=go2` (rays, nav, filter) |
| 3 | `ros2 launch rl_planner exploration.launch.py reliable_range:=<bước 3> cloud_topic:=/lidar/points` — gồm octomap, planner (tham số lúc train), splitter, monitor. Kiểm tra TF `map → odom → base → lidar_link` |
| 4 | `ros2 bag record /way_point /navigation_goal /nav_outcome /waypoint_outcome /cmd_vel /odom /projected_map /runtime` |

Gate vòng kín đã chạy được **không cần Isaac** với `deployment/interface/test/fake_world.py`
(map `room_1`, 900 s mô phỏng: phủ 0.96 khi không ép chặn, 0.95 khi ép chặn 20%).

**Gate:**
- Go2 tự khám phá **một tầng trong nhà** (ví dụ `scenes_usd/vmo_6th_floor` hoặc map dựng tường từ
  CogniPlan eval) tới khi hết frontier, **không cần can thiệp**.
- Không ngã.
- Mọi lần blocked đều dẫn tới replan.

**Lỗi thường gặp ở bước này:** thời gian sim và wall-clock lệch (`use_sim_time` + `/clock`); frame
của goal (map hay body); DDS hai bên không thấy nhau (`ROS_DOMAIN_ID`, `RMW_IMPLEMENTATION`).

---

## Bước 11: Thí nghiệm và đóng gói

**Thí nghiệm chính** (cùng mapping, cùng splitter, cùng navigator, loco và filter; chỉ đổi explorer):
- ARiADNE gốc / ARiADNE fine-tune / utility frontier / nearest frontier
- Scene giữ riêng: phòng, hành lang, nhánh, vòng lặp (ghi trong manifest), seed cố định, ≥ 3 seed
  mỗi scene.
- Chỉ số:
  - độ phủ theo quãng đường và thời gian
  - thời gian/quãng đường để đạt 90% / 95%
  - số waypoint thất bại
  - số lần chạm vật cản
  - số lần ngã
  - số lần cần can thiệp (phải bằng 0)
- Chỉ sau khi có kết quả sạch mới thêm nhiễu odometry (trôi 1–2%, nhiễu yaw).

**Đóng gói:**
- config chạy được, hướng dẫn train/eval, manifest map
- checkpoint kèm sha256
- video demo trên một layout lớn giữ riêng
- bảng kết quả kèm các trường hợp thất bại; episode chưa hoàn thành vẫn tính vào mẫu số

---

## Bước 12 (không cần GPU): Vòng kín trong Gazebo

**Mục tiêu:** chạy cả stack (ARiADNE+ → splitter → REASAN nav/filter → locomotion) trên máy không
có GPU, dùng Go2 của rl_sar trong Gazebo Classic thay cho vm_isaac. Chi tiết: `deployment/gazebo/README.md`.

**Làm gì:**
1. Đặt `RL_SAR_DIR` (rl_sar đã build) và, nếu dùng world CMU, `CMU_ENV_DIR` trong `run.env`.
2. `GZ_GOAL="3 0" ./run.sh gazebo`: chỉ thử một goal của REASAN trên `earth.world`, không có explorer.
3. Đặt goal sát vật cản: kiểm tra `/estimated_rays` thấy vật cản và filter có can thiệp.
4. `GZ_WORLD=indoor_bounded.world ./run.sh gazebo`: khám phá trọn vẹn, kết quả do `run_logger` ghi.

Script tự áp overlay cho rl_sar (`deployment/gazebo/install.sh`), build workspace, rồi bật lần lượt
Gazebo, `rl_sim` (đã remap sang `/cmd_vel_loco`), các node `sim_reasan --robot=go2` (chuyển sang sim
time), và `gazebo_stack.launch.py` (gồm `cloud_relay`, `cmd_gate`, `go2_bringup` và planner).

**Chạy đủ 48 run** (16 world × 3 spawn, khoảng 54 giờ trên laptop; chạy lại sẽ bỏ qua run đã xong):

```bash
GZ_REACHABLE=1 GZ_FALL_RECOVERY=10 GZ_DIRECT_NAV=1 GZ_SUFFIX=0 GZ_STALL_S=300 \
    deployment/gazebo/campaign.sh deployment/gazebo/campaign_spawns.txt
```

Với `GZ_DIRECT_NAV=1`, waypoint của explorer đi thẳng vào REASAN nav, không qua A* của splitter. Fallback của
explorer (sơ đồ trong `README.md` ở gốc) chỉ chạy khi policy bị kẹt.

**Kiểm tra (gate):** Go2 đứng dậy và `/loco_ready` lên true. Ở bài goal đơn, robot dừng cách goal
dưới 0.5 m. Ở bài khám phá, `recorder_summary.json` có
`explored_rate` ≥ 0.95. Số lần ngã (`falls` trong `*_summary.json`) phải được báo kèm kết quả.

**Khác với Isaac Sim (cần nhớ khi so số):**
- Locomotion mặc định là `loco_1` của REASAN, chạy trong rl_sar (`GZ_LOCO=himloco` để dùng HIMLoco). `cmd_gate`
  giữ đúng dải lệnh nav/filter đã train: vx ∈ [0, 2.5], vy ±1.5, wz ±3.0.
- Định vị lấy ground truth của Gazebo, chưa có trôi odometry.
- LiDAR là loại 16 tia ±15° đặt tại (0.28, 0, 0.18), không phải Mid360. Tầm đo tối thiểu đã hạ
  từ 0.9 xuống 0.3 m: với 0.9 m, filter không thấy được vật cản gần. Điểm rơi trên thân robot do
  `cloud_relay` loại bỏ.
- Khi dùng splitter, `reliable_range` đặt 4 m (`GZ_RELIABLE_RANGE`), không lấy 10 m từ `outcome_model.json`.
- Gazebo trên CPU chạy chậm hơn thời gian thực; mọi node đều dùng `/clock`.

**Đầu ra:** `results/gazebo/` (số liệu, hình, video; ghép video bằng `sync_videos.py`), log ở `results/logs/gazebo_*`.

---

## Lỗi hay gặp

1. **Lệch tham số giữa train và deploy explorer.** Luận văn CogniPlan đã gặp: deploy với
   NODE_RES 2.0 / SR 20 trong khi train với 3.6 / 16 làm phân phối đầu vào lệch, và policy ra
   waypoint vô nghĩa (ghi chú trong `go2_pipeline.launch.py`). Repo large-scale train với
   NODE_RESOLUTION 4.0 / SR 16; ROS planner mặc định 2.0 / 20 (tác giả dùng cùng checkpoint, nhờ
   chuẩn hóa và rarefaction).
   → **Thử cả hai cấu hình trong bước 4** (eval 2D với tham số giống ROS) trước khi chốt, rồi dùng
   **một bộ tham số** cho cả fine-tune lẫn deploy.
2. **Thứ tự khớp Go2** khác nhau giữa Isaac Lab, Isaac Sim và SDK Unitree. Luôn map theo tên.
3. **Không reset trạng thái LSTM** (h, c) của loco, nav, filter khi reset episode, hoặc reset nhầm
   giữa chừng.
4. **Scale observation:** loco nhân lệnh tuyến tính ×2.0, góc ×0.25; ang_vel ×0.25; joint_vel ×0.05.
   Thiếu một hệ số là robot đi lệch.
5. **Goal của nav là mét trong body frame, không chuẩn hóa.** Goal xa hơn khoảng 7.5 m nằm ngoài
   phân phối lúc train, nên splitter phải cắt.
6. **Tia clip 3 m:** vật cản xa hơn 3 m nav không thấy. Đó là việc của tầng global.
7. **Rò dữ liệu:** dùng map eval để train explorer, hoặc để fit outcome model rồi lại đánh giá trên
   chính nó.
