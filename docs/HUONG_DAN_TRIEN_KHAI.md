# Hướng dẫn triển khai

Go2 tự khám phá bản đồ chưa biết bằng ba tầng học tăng cường:

**ARiADNE+** (chọn chỗ đi tiếp) → **REASAN nav + filter** (đi tới đó, tránh vật cản) → **loco_1** (điều khiển chân)

Vòng kín chạy trong **Gazebo**, không cần GPU. Tài liệu này nói cách chạy lại, cách đọc kết quả, các bước train/đo phía
sau và những lỗi đã gặp. Tổng quan và bảng kết quả đầy đủ: [`README.md`](../README.md).

| Cần gì | Xem |
|---|---|
| Chạy robot khám phá trong Gazebo | [Phần 2](#2-chạy-trong-gazebo-bước-12) |
| Train, đo navigator, fine-tune explorer | [Phần 3](#3-train-và-đo-bước-26) |
| Các node nối explorer với navigator | [Phần 4](#4-interface-bước-9) |
| Observation, action, tần số, tham số | [Phần 5](#5-thông-số-tham-chiếu) |
| Việc chưa làm | [Phần 6](#6-việc-tiếp-theo) |
| Robot đi sai, run hỏng | [Phần 7](#7-lỗi-hay-gặp) |

Sơ đồ (mở bằng [draw.io](https://app.diagrams.net)):
- [`architecture.drawio`](architecture.drawio): toàn hệ thống, gồm cả phần train offline.
- [`diagrams.drawio`](diagrams.drawio): trang 1 là các khối lúc chạy, trang 2 là luồng xử lý và fallback.

---

## 1. Tình trạng

Số bước trùng với số in ra trong log của `run.sh`.

| Bước | Việc | Tình trạng | Kết quả |
|---|---|---|---|
| 2 | Đo locomotion (Isaac Lab) | xong | bám lệnh sai số < 15 % với vx −1…2, vy ±1 m/s, wz ±2 rad/s |
| 3 | Đo navigator, fit outcome model (Isaac Lab) | xong | 6000 lượt, 98,9 % tới đích |
| 4 | Baseline explorer 2D | xong | ARiADNE+ có chống lặp: 322 m, 100 % hoàn thành |
| 5 | Môi trường 2D có navigator thất bại | xong | unit test qua |
| 6 | Fine-tune explorer | xong, **không đạt** | 343 m so với 325 m của bản gốc, nên vẫn dùng bản gốc |
| 9 | Interface: splitter, outcome monitor | xong | chạy trong mọi run Gazebo |
| 12 | **Vòng kín trong Gazebo** | xong | 48/48 run đạt ER 0,95 |
| – | Baseline frontier trong Gazebo | **chưa làm** | xem [Phần 6](#6-việc-tiếp-theo) |
| 7, 8, 10, 11 | Vòng kín trong Isaac Sim | code đã viết, chưa chạy | hướng phát triển |

**ER** (explored rate) là phần diện tích đi được theo ground truth mà robot đã nhìn thấy.

---

## 2. Chạy trong Gazebo (Bước 12)

### 2.1 Chuẩn bị

Ubuntu 22.04, ROS 2 Humble, Gazebo Classic, và:

```bash
sudo apt install ros-humble-octomap-server
```

| Thành phần | Khai báo trong `run.env` |
|---|---|
| [rl_sar](https://github.com/fan-ziqi/rl_sar) đã build | `RL_SAR_DIR` |
| [Môi trường CMU](https://github.com/HongbiaoZ/autonomous_exploration_development_environment) đã build | `CMU_ENV_DIR` |
| Env conda có torch cho planner | `ROS_CONDA_ENV` |

Hai thứ **không có trong git**: checkpoint đã train và các node ROS `sim_reasan` (code nội bộ). Trên máy đang có đủ, chạy
`./run.sh pack` rồi giải nén file tar vào bản clone; nếu để `sim_reasan` ở chỗ khác thì đặt `SIM_DIR`. Thiếu chúng thì vòng
kín không khởi động được. File tar có code nội bộ, đừng đưa lên mạng.

```bash
cp run.env.example run.env      # rồi điền ba đường dẫn trên
```

`run.sh` tự áp bản vá cho rl_sar (`deployment/gazebo/install.sh`). Nếu nó báo `rl_sim` cũ, build lại rl_sar rồi chạy tiếp.

### 2.2 Thử từng nấc

Mỗi nấc chạy được rồi mới sang nấc sau, để khi hỏng thì biết hỏng ở tầng nào.

```bash
# 1. Chỉ navigator: đứng dậy, đi tới goal cách 3 m, không có explorer
GZ_GOAL="3 0" ./run.sh gazebo

# 2. Một vùng nhỏ, khám phá trọn vẹn
GZ_WORLD=indoor_bounded.world GZ_SPAWN="-0.07 45.82 0.51" GZ_ER_TARGET=0.95 ./run.sh gazebo
```

| Nấc | Đạt khi |
|---|---|
| 1 | `/loco_ready` lên `true`, robot dừng cách goal dưới 0,5 m |
| 1, goal sát vật cản | `/estimated_rays` thấy vật cản và filter đổi lệnh |
| 2 | `recorder_summary.json` có `explored_rate` ≥ 0,95 |

`run.sh` bật lần lượt: Gazebo → `rl_sim` (chạy loco_1) → các node REASAN → `gazebo_stack.launch.py`. Explorer chỉ được bật
sau khi robot đã đứng: bật sớm hơn, bản đồ gần như trống và nó báo "Exploration Completed" ngay.

Thêm `GZ_GUI=true` để xem trực tiếp (chậm hơn).

### 2.3 Chạy cả loạt

48 run = 16 world × 3 spawn, khoảng 54 giờ trên laptop:

```bash
GZ_REACHABLE=1 GZ_FALL_RECOVERY=10 GZ_DIRECT_NAV=1 GZ_SUFFIX=0 GZ_STALL_S=300 \
    deployment/gazebo/campaign.sh deployment/gazebo/campaign_spawns.txt
```

- Run xong để lại `results/gazebo/campaign/<tên>.done`. Chạy lại lệnh trên sẽ bỏ qua các run đó, nên dừng giữa chừng không
  mất gì. Muốn chạy lại một run thì xóa file `.done` của nó.
- Run hỏng được thử lại tối đa 2 lần.
- Tắt chế độ tự ngủ của máy: ngủ giữa chừng là hỏng run.
- Máy ít RAM thì chạy kèm `deployment/gazebo/mem_guard.sh <file pid> 1200` để dừng êm khi RAM trống dưới 1200 MB.

### 2.4 Đọc kết quả

Mỗi run có một thư mục trong `results/gazebo/`:

| File | Nội dung |
|---|---|
| `recorder_summary.json` | ER cuối, thời gian tới ER 0,5 / 0,8 / 0,9 / 0,95, quãng đường |
| `er_timeline.csv` | ER theo thời gian |
| `trajectory.csv` | vị trí robot theo thời gian |
| `path_final.png`, `path_progress.gif` | bản đồ và đường đi |
| `chase.mp4` | camera bám theo robot |
| `run_config.json` | cấu hình đã dùng |

Cạnh thư mục đó là `<tên>_summary.json`: số waypoint thất bại (`waypoint_failures`) và số lần ngã (`falls`). Bảng gộp mọi
run: `results/gazebo/campaign/campaign.csv`.

Thời gian luôn là **giây mô phỏng, tính từ waypoint đầu tiên**. Gazebo trên CPU chạy chậm hơn thời gian thực (thường
0,1–0,4 lần), nên đừng so bằng giờ đồng hồ.

Ghép video chase và bản đồ khớp từng frame:

```bash
cd deployment/gazebo/gazebo_bridge
python3 -m gazebo_bridge.sync_videos <thư mục ra> <thư mục run>...
```

### 2.5 Cấu hình quan trọng

| Biến | Mặc định | 48 run | Ý nghĩa |
|---|---|---|---|
| `GZ_WORLD`, `GZ_SPAWN` | `earth.world`, `0 0 0.5` | theo danh sách | world và điểm xuất phát |
| `GZ_ER_TARGET` | 0,90 | 0,95 | dừng khi đạt ER này |
| `GZ_SIM_BUDGET` | 600 | 3600 | trần thời gian mô phỏng (s) |
| `GZ_DIRECT_NAV` | 0 | 1 | 1: waypoint đi thẳng tới REASAN; 0: cắt thành sub-goal bằng A* |
| `GZ_REACHABLE` | 0 | 1 | 1: bỏ qua frontier mà robot không chui tới được |
| `GZ_FALL_RECOVERY` | 0 | 10 | số lần tối đa dựng robot dậy tại chỗ; 0: ngã là kết thúc |
| `GZ_STALL_S` | 300 | 300 | bản đồ không lớn thêm trong từng này giây thì fallback chạy; 0: tắt |
| `GZ_LOCO` | `loco1` | `loco1` | `himloco` để dùng locomotion của rl_sar |

Mọi world dùng chung một cấu hình, không chỉnh riêng cho world nào. Danh sách đầy đủ: `run.env.example` và đầu `run.sh`.

### 2.6 Khi policy bị kẹt

Policy chọn mọi waypoint khi bản đồ còn lớn thêm. Fallback chỉ chạy trong hai trường hợp:

1. **Không node nào của đồ thị thấy frontier.**
2. **Diện tích đã biết tăng dưới 1 % trong 300 s.**

Khi đó robot đi tới frontier gần nhất tới được (tính theo đường đi), rồi trả quyền lại cho policy. Đi tới nơi, hoặc bị chặn,
thì frontier đó không được chọn lại. Riêng khi robot **ngã** thì frontier vẫn được giữ, vì ngã không có nghĩa là không tới
được. Hết frontier trong trường hợp 1 là khám phá xong.

4/48 run có dùng fallback. Khi báo kết quả phải nói rõ điều này: ở indoor_fullmap spawn 3, policy dừng ở ER 0,80 và fallback
mở nốt phần còn lại. Chi tiết từng luật: [`deployment/gazebo/README.md`](../deployment/gazebo/README.md#explorer-safeguards).

### 2.7 Giới hạn của mô phỏng

- Định vị là ground truth, chưa có trôi odometry.
- LiDAR 16 tia ±15°, đặt tại (0,28; 0; 0,18) m. Lúc train REASAN dùng Mid360.
- Bản đồ 2D lấy vật cản trong dải cao 0,45–1,2 m, nên không dùng được cho địa hình dốc.
- Mỗi spawn mới chạy một lần, chưa có độ lệch chuẩn.

---

## 3. Train và đo (Bước 2–6)

Cần GPU NVIDIA và Isaac Lab 2.3.2. Một lệnh chạy hết, bước nào có kết quả rồi thì bỏ qua:

```bash
./run.sh                 # setup → loco → nav → fit → finetune → eval2d → deploy
./run.sh loco            # một bước; FORCE=1 để làm lại
./run.sh status          # bước nào đã xong
./run.sh test            # unit test, chỉ cần CPU
```

Bước cuối `deploy` là vòng kín trong Isaac Sim, chưa chạy lần nào. Để dừng trước nó, chạy từng bước một.

Dùng env conda riêng (`setup` tự tạo): bản `rsl_rl` ở đây trùng tên với `rsl_rl` của các project khác và sẽ ghi đè lên nhau.

### Bước 2: Đo locomotion

`navigation/scripts/loco_check.py` giữ mỗi lệnh vận tốc 5 s trên 64 robot, đo sai số trong 3 s cuối.

| Lệnh | Sai số tương đối |
|---|---|
| tiến 0,5–2,0 m/s | 4–6 % |
| lùi 0,5–1,0 m/s | 10–15 % |
| ngang ±0,5 / ±1,0 m/s | 5–10 % |
| xoay ±1 / ±2 rad/s | 4–5 % |

Dừng từ 1,5 m/s mất 0,24 m. Chỉ có 3 % robot ngã ở bài dừng gấp, các bài khác không ngã. Kết quả: `results/loco_limits.yaml`.

### Bước 3: Đo navigator và fit outcome model

Explorer cần biết navigator đáng tin tới đâu.

1. `nav_eval.py` dựng tường từ 150 bản đồ eval, cho robot đi tới 6000 goal cách 1–10 m.
2. `fit_outcome_model.py` fit xác suất tới đích và thời gian đi theo độ dài, khoảng hở và góc quay.

| Khoảng cách goal | Tới đích |
|---|---|
| 1–6 m | 99,4–99,9 % |
| 6–9 m | 98,1–98,4 % |
| 9–10 m | 96,7 % |

Bảng tính trên cả 6000 lượt, theo khoảng cách đường thẳng. `results/outcome_bins.csv` cho số cao hơn vì chỉ lấy các cặp điểm
nhìn thẳng thấy nhau, và mô hình cũng fit trên phần đó.

- Điều kiện để đi tiếp là ≥ 90 % ở 3–5 m. Đạt, nên không cần train lại nav.
- `reliable_range` ra 10 m, nhưng đó chỉ là **giới hạn của bài đo**. Trong Gazebo vẫn dùng 4 m khi cắt sub-goal.
- Bài đo chỉ có đường hở từ 0,6 m trở lên. Đừng dùng mô hình này để đoán cho khe hẹp hơn (xem Bước 6).

### Bước 4: Baseline explorer 2D

150 bản đồ eval, navigator lý tưởng (waypoint nào cũng tới):

```bash
cd exploration
./download_maps.sh       # bản đồ không nằm trong git
python eval_driver.py --ckpt model/pretrained/checkpoint.pth
```

| Cách chọn waypoint | Hoàn thành | Quãng đường (m) | Tới 90 % (m) | Tới 99 % (m) |
|---|---|---|---|---|
| ARiADNE+ (argmax) | 97,3 % | 362 | 260 | 308 |
| **ARiADNE+ có chống lặp** | 100 % | **322** | 261 | 310 |
| nearest frontier | 100 % | 358 | 271 | 330 |
| utility frontier | 100 % | 352 | **245** | **305** |

ARiADNE+ đi tổng quãng đường ngắn nhất, nhưng utility frontier phủ 90 % sớm hơn. Bản argmax thuần có thể lặp qua lại giữa
hai node khi frontier còn lại ở xa hơn khoảng 40 m, nên lúc chạy thật luôn bật chống lặp.

### Bước 5: Cho navigator biết thất bại

Trong môi trường 2D gốc, robot luôn tới được waypoint. Bật `NAV_OUTCOME_MODEL` thì mỗi bước đi có thể **bị chặn**, theo xác
suất đo ở Bước 3:

- robot đứng lại ở node cũ, mất thời gian và bị phạt `FAIL_PENALTY`
- cạnh đó bị che trong vài bước, giống hệt nhau cho policy và critic
- tắt cờ thì môi trường chạy y như bản gốc

### Bước 6: Fine-tune explorer

```bash
cd exploration
EXPL_PARAMS=configs/finetune_navaware.json python driver.py      # SAC, khoảng 8 GB VRAM, 20 GB RAM
```

Đánh giá trên 150 bản đồ eval, bật outcome model cho mọi cách:

| Cách | Quãng đường (m) | Tới 90 % (m) | Số lần bị chặn / map |
|---|---|---|---|
| **ARiADNE+ gốc** | **324,8** | 263,9 | **0,53** |
| ARiADNE+ fine-tune | 343,0 | 273,2 | 0,69 |
| utility frontier | 357,1 | **247,7** | 0,63 |
| nearest frontier | 363,6 | 274,4 | 0,85 |

**Fine-tune kém hơn bản gốc.** Khoảng 24 % cạnh trong đồ thị 2D có khoảng hở dưới 0,6 m, tức ngoài vùng đã đo. Mô hình ngoại
suy ở đó gây ra khoảng 88 % số lần bị chặn, nên policy học né các cạnh hẹp thay vì đi ngắn hơn.

Cách sửa đã có trong code: không ngoại suy ngoài vùng đo, fit lại mô hình, giảm mức phạt xuống 0,1
(`configs/finetune_navaware_v2.json`). Cấu hình này **chưa được train**.

---

## 4. Interface (Bước 9)

Package `deployment/interface`. Phần tính toán là Python thuần, test được mà không cần ROS.

### 9a. `subgoal_splitter`

Nhận waypoint từ explorer, phát goal cho navigator. Có hai chế độ:

- **Trực tiếp** (`GZ_DIRECT_NAV=1`, dùng trong 48 run): waypoint chính là goal.
- **Cắt sub-goal**: tìm đường A* trên bản đồ đã nới vật cản 0,35 m, cắt thành đoạn dài tối đa 0,8 × `reliable_range`, và cắt
  thêm ở khúc quay trên 60°.

Waypoint mới cách waypoint đang đi dưới 2 m thì bỏ qua, để robot khỏi giật.

### 9b. `outcome_monitor`

Theo dõi từng goal và báo một trong bốn kết quả:

| Kết quả | Điều kiện |
|---|---|
| `reached` | còn cách dưới 0,5 m |
| `blocked` | 4 s không tiến gần thêm 0,2 m, cũng không quay về hướng goal thêm 0,3 rad |
| `timeout` | quá 3 × khoảng cách / (1 m/s) + 5 s |
| `fell` | thân robot nghiêng quá khoảng 41° |

Kết quả khác `reached` được gửi về explorer qua `/waypoint_outcome`. Explorer che cạnh dẫn tới waypoint đó một thời gian và
chọn lại ngay.

### Topic

| Topic | Từ → tới | Nội dung |
|---|---|---|
| `/velodyne_points` | Gazebo → `cloud_relay` | điểm LiDAR thô |
| `/lidar/points` | `cloud_relay` → OctoMap, ray estimation | đã bỏ điểm rơi trên thân robot |
| `/projected_map` | OctoMap → explorer, splitter | bản đồ 2D |
| `/way_point` | explorer → splitter | điểm cần tới |
| `/navigation_goal` | splitter → nav, monitor | goal hiện tại |
| `/estimated_rays` | ray estimation → nav, filter | khoảng cách 180 hướng quanh robot |
| `/navigation_vel_cmd` | nav → filter | vận tốc mong muốn |
| `/cmd_vel` | filter → `cmd_gate` | vận tốc an toàn |
| `/cmd_vel_loco` | `cmd_gate` → loco_1 | đã kẹp giới hạn, bằng 0 khi robot chưa sẵn sàng |
| `/nav_outcome` | monitor → splitter | kết quả từng goal |
| `/waypoint_outcome` | splitter → explorer | kết quả cả waypoint |

Thử vòng này không cần Gazebo: `deployment/interface/test/fake_world.py` (robot điểm trên bản đồ 2D, `--block-prob` để giả bị
chặn).

---

## 5. Thông số tham chiếu

Lấy từ code train. Lúc triển khai phải khớp từng số.

**Explorer** (planner ROS và lúc train dùng cùng giá trị)

| Thông số | Giá trị |
|---|---|
| Ô bản đồ | 0,4 m |
| Khoảng cách node | 4,0 m |
| Tầm cảm biến | 16 m (utility tính trong 0,8 × 16 m) |
| Ô frontier | 0,8 m |
| Tần số chọn lại | 2,5 Hz |

**loco_1** (50 Hz, LSTM 256)

| Observation (45) | Số chiều |
|---|---|
| vận tốc góc × 0,25 | 3 |
| hướng trọng lực trong hệ thân | 3 |
| lệnh vx, vy × 2,0 | 2 |
| lệnh wz × 0,25 | 1 |
| góc khớp − góc mặc định | 12 |
| vận tốc khớp × 0,05 | 12 |
| action trước (thô) | 12 |

Từ action ra góc khớp: `a' = 0,8·a + 0,2·a_trước` → × 0,25 → khớp hip × 0,5 → cộng góc mặc định. PD 35 / 0,5: file cấu hình
ghi 25, nhưng code của env ghi đè thành 35.

**nav_1 và filter_1** (50 Hz, LSTM)

| | nav_1 (11 + 180 tia) | filter_1 (12 + 180 tia) |
|---|---|---|
| chung | vận tốc góc × 0,25 (3), hướng trọng lực (3) | như bên trái |
| riêng | goal xy trong hệ thân, cắt ở 3 m (2), action trước (3) | lệnh của nav (3), action trước (3) |
| ra | vx, vy, wz | vx, vy, wz |

- Tia: 180 hướng, ở ba độ cao 0 / 0,1 / 0,2 m so với `base`, cắt ở 3 m.
- Giới hạn lệnh: |vx| ≤ 2,5 và |vy| ≤ 1,5 m/s, |wz| ≤ 3,0 rad/s. loco_1 chỉ được train với vx ≥ 0, nên trong Gazebo
  `cmd_gate` không cho lùi.
- Goal lúc train xa tối đa 7,5 m, nhưng nav chỉ nhận hướng và khoảng cách đã cắt ở 3 m. Vì vậy waypoint xa hơn vẫn đi được
  khi đường tới đó thoáng.

---

## 6. Việc tiếp theo

1. **Baseline frontier trong Gazebo.** Quan trọng nhất: hiện chỉ có ARiADNE+ chạy vòng kín, nên chưa kết luận được RL tốt hơn
   frontier. Giữ nguyên nav, loco, spawn, ngưỡng dừng và fallback, chỉ đổi cách chọn waypoint. `exploration/baselines.py` đã
   có sẵn `nearest` và `utility`. Ước tính theo ARiADNE+: 36 run vùng nhỏ khoảng 19 giờ, 12 run bản đồ đầy đủ khoảng 35 giờ.
2. **Fine-tune lại** với `finetune_navaware_v2.json`, chỉ thay bản gốc nếu tốt hơn trên 150 bản đồ eval.
3. **Thêm nhiễu odometry** (trôi 1–2 %, nhiễu góc), vì định vị hiện là ground truth.
4. **Isaac Sim** (Bước 7, 8, 10, 11). Phần thêm cho Go2 nằm ở [`deployment/sim`](../deployment/sim/), test bằng CPU đã qua,
   chưa chạy trong simulator. Khi chạy, đặt `DEPLOY_SCENE` trong `run.env` rồi làm theo thứ tự: locomotion bám lệnh như
   Bước 2 → navigator tới goal 1–5 m → khám phá trọn một tầng.
5. **Robot thật.**

Khi so sánh các cách khám phá, luôn báo: ER theo thời gian và quãng đường, thời gian tới 90 % / 95 %, số waypoint thất bại, số
lần ngã, số run có dùng fallback. Run không hoàn thành vẫn phải tính vào mẫu số.

---

## 7. Lỗi hay gặp

**Explorer**

- **Waypoint vô nghĩa.** Thường do tham số lúc chạy khác lúc train. Bản ROS gốc mặc định node 2,0 m và tầm 20 m, còn
  checkpoint này train với 4,0 / 16. `exploration.launch.py` đã đặt đúng, đừng chạy planner bằng tham số mặc định.
- **Báo "Exploration Completed" ngay khi bắt đầu.** Explorer được bật lúc robot còn nằm. Để `run.sh` tự bật.
- **ER đứng yên nhiều phút.** Tìm `exploration stalled` trong `results/logs/gazebo_<tên>_planner.log` để biết fallback có chạy
  không. LiDAR nhìn xuyên qua vài tường mỏng trong tunnel và indoor, nên diện tích đã biết vẫn tăng ở ngoài bản đồ và fallback
  kích hoạt muộn.
- **Planner lỗi giữa chừng.** Tìm `planning step failed` trong cùng log. Lỗi lẻ được bỏ qua, 25 lỗi liên tiếp thì planner thoát
  và campaign chạy lại run đó.

**Navigator và locomotion**

- **Robot giật, lệnh đảo dấu liên tục.** Kiểm tra TF `odom → base`. Thiếu nó, node tia giữ giá trị ban đầu 1 m ở mọi hướng,
  tức là robot tưởng mình bị vây kín.
- **Không thấy vật cản gần.** Tầm tối thiểu của LiDAR phải là 0,3 m. Bản gốc 0,9 m che mất phần sát robot.
- **Đi lệch hoặc ngã ngay.** Kiểm tra theo thứ tự: thứ tự khớp (luôn ghép theo **tên**), PD, hệ số scale của observation,
  reset trạng thái LSTM, tần số 50 Hz.
- **Ngã lúc mới đứng dậy.** Thỉnh thoảng loco_1 lật khi vào chế độ RL. Đây là run hỏng, `campaign.sh` tự chạy lại.
- **Robot kẹt trong ngõ cụt.** Nav chỉ thấy vật cản trong vòng 3 m và chỉ biết hướng tới goal, nên không tự tìm đường vòng.
  Tránh ngõ cụt là việc của explorer: waypoint bị `blocked` thì explorer chọn hướng khác.

**Gazebo**

- **Robot lơ lửng trong forest.** World gốc của CMU đặt trọng lực bằng 0. Dùng các world `forest_*` trong repo, đã sửa.
- **gzserver sập khi bật camera.** Camera cần `DISPLAY`. Đặt `GZ_VIDEO=0` để tắt.

**Đánh giá**

- **Rò dữ liệu.** `maps_eval` chỉ để đánh giá và đo navigator, không bao giờ đưa vào train explorer.
- **Đổi spawn hay cấu hình sau khi thấy kết quả xấu.** Muốn đổi thì đổi quy tắc cho mọi world rồi chạy lại hết.
