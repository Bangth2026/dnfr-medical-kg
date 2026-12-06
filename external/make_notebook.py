"""Builds DNFR_external_baselines_colab.ipynb (run: python make_notebook.py)."""
import json
cells = []
def md(s): cells.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n")))
def code(s): cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n")))

md("""
# BioPathNet và TxGNN trên các split của bài DNFR (Google Colab, GPU)

Notebook này chạy hai baseline GNN mà bài báo chưa chạy được vì thiếu GPU, **trên đúng các split leave-dyad-out của bài** và chấm bằng **đúng quy ước xếp hạng của bài** (filtered, hòa tính nửa, ứng viên là mọi nút cùng loại với đích). Script chấm điểm đã được kiểm tra: tái tạo đúng MRR của baseline popularity trong `results/hkg_DpS.json`.

**Cách dùng**
1. `Runtime > Change runtime type > GPU` (nên chọn A100 hoặc L4; T4 dùng được nhưng phải giảm `BATCH`).
2. Chạy lần lượt từng ô từ trên xuống. Ô 2 gắn Google Drive để kết quả không mất khi Colab ngắt; khi chạy lại, các split đã xong sẽ được bỏ qua.
3. Khi xong, ô cuối nén thư mục kết quả thành `dnfr_external_results.zip`. Thầy gửi tệp đó lại cho em để đưa vào bài.

Phần A (BioPathNet) là phần chính. Phần B (TxGNN) chỉ chạy trên tác vụ PrimeKG `pkg_ind`, vì TxGNN được xây cho PrimeKG.
""")
code("""
# 1. Kiểm tra GPU
!nvidia-smi
import torch, sys
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| Python", sys.version.split()[0])
""")
code("""
# 2. Gắn Google Drive để lưu kết quả (bỏ qua ô này nếu không muốn; kết quả khi đó nằm trong /content)
from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/dnfr_external_results'
import os; os.makedirs(OUT, exist_ok=True); print(OUT)
""")
code("""
# 3. Cấu hình: tác vụ, split, số epoch. Bài dùng 10 split cho het_CtD, het_DpS, hkg_DpS và 2 split cho pkg_ind.
import os
OUT = globals().get('OUT', '/content/dnfr_external_results'); os.makedirs(OUT, exist_ok=True)
TASKS = {'hkg_DpS': range(10), 'het_DpS': range(10), 'het_CtD': range(10), 'pkg_ind': range(2)}
BATCH = 8        # A100/L4: 8; T4 (16 GB): 2-4 trên Hetionet; giảm nếu báo CUDA out of memory
EPOCHS = 8       # như cấu hình PrimeKG của BioPathNet
""")
code("""
# 4. Mã nguồn bài (nhánh tfs) và dữ liệu
%cd /content
!test -d dnfr-medical-kg || git clone -q -b tfs https://github.com/Bangth2026/dnfr-medical-kg
%cd /content/dnfr-medical-kg
!python download_data.py            # Hetionet và PrimeKG, kiểm tra MD5 (vài phút)
!python dnfr/prepare_data.py het hkg pkg
""")
md("""
## Phần A. BioPathNet

Cài torchdrug và torch_scatter cho đúng phiên bản torch có sẵn trên Colab. Nếu không có bản dựng sẵn, torch_scatter sẽ được biên dịch (khoảng 20–40 phút, chỉ lần đầu). torchdrug 0.2.1 (bản cuối, 2023) cần vài bản vá nhỏ để chạy với torch và RDKit mới; `patch_torchdrug.py` làm việc đó. Lần chạy đầu, torchdrug tự biên dịch các phép nhân ma trận thưa (vài phút).
""")
code("""
# 5. Cài BioPathNet (github.com/emyyue/biopathnet) và các phụ thuộc
import torch, subprocess, sys, re
tv = re.match(r'(\\d+\\.\\d+)', torch.__version__).group(1)
cu = 'cu' + torch.version.cuda.replace('.', '') if torch.version.cuda else 'cpu'
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--only-binary=:all:', 'torch_scatter',
                    '-f', f'https://data.pyg.org/whl/torch-{tv}.0+{cu}.html'])
if r.returncode != 0:
    print('Không có bản dựng sẵn; biên dịch torch_scatter...')
    !pip install -q ninja && MAX_JOBS=4 pip install --no-build-isolation torch_scatter
!pip install -q easydict pyyaml decorator lmdb rdkit ogb ninja jinja2 fair-esm tqdm
!pip download -q --no-deps torchdrug==0.2.1 -d /tmp/td && pip install -q --no-deps --ignore-requires-python /tmp/td/torchdrug-0.2.1-py3-none-any.whl
!python external/patch_torchdrug.py   # vá các lỗi tương thích của torchdrug 0.2.1 với torch/RDKit mới
!test -d /content/biopathnet || git clone -q https://github.com/emyyue/biopathnet /content/biopathnet
import torch_scatter, torchdrug; print('torch_scatter', torch_scatter.__version__, '| torchdrug', torchdrug.__version__)
""")
code("""
# 6. Chạy thử nhanh trên 1 split của HKG, 1 epoch (khoảng 1–2 phút) để chắc môi trường chạy được
!python external/export_split.py hkg_DpS 0 /content/splits/hkg_DpS_s0
!python external/bpn_run.py /content/biopathnet /content/splits/hkg_DpS_s0 /content/test_bpn.json --gpus "[0]" --batch_size {BATCH} --epochs 1
""")
code("""
# 7. Chạy toàn bộ: mỗi split ghi một tệp JSON vào OUT; split đã có kết quả sẽ được bỏ qua
import os, subprocess, json
for task, seeds in TASKS.items():
    for s in seeds:
        res = f'{OUT}/biopathnet_{task}_seed{s}.json'
        if os.path.exists(res):
            print('đã có', res); continue
        sd = f'/content/splits/{task}_s{s}'
        subprocess.run(['python', 'external/export_split.py', task, str(s), sd], check=True)
        p = subprocess.run(['python', 'external/bpn_run.py', '/content/biopathnet', sd, res, '--gpus', '[0]',
                            '--batch_size', str(BATCH), '--epochs', str(EPOCHS)], capture_output=True, text=True)
        print(p.stdout[-600:]);
        if p.returncode != 0:
            print(p.stderr[-3000:]); open(f'{OUT}/ERROR_biopathnet_{task}_seed{s}.txt', 'w').write(p.stderr)
""")
code("""
# 8. Tóm tắt BioPathNet (trung bình MRR theo tác vụ)
import glob, json, numpy as np
for task in TASKS:
    fs = sorted(glob.glob(f'{OUT}/biopathnet_{task}_seed*.json'))
    m = [json.load(open(f))['metrics']['MRR'] for f in fs]
    if m: print(f'{task:8s} {len(m)} split  MRR = {np.mean(m):.3f} ± {np.std(m, ddof=1) if len(m) > 1 else 0:.3f}')
""")
md("""
## Phần B. TxGNN (chỉ tác vụ PrimeKG `pkg_ind`)

TxGNN cần thư viện DGL, mà DGL chỉ có bản dựng sẵn cho torch đến 2.4. Vì vậy phần B cài riêng torch 2.4 và DGL 2.4 (CUDA 12.1), **sau đó khởi động lại phiên** (`Runtime > Restart session`) rồi chạy tiếp ô B2. Nên chạy phần B **sau khi phần A đã xong**, vì việc đổi torch làm phần A không chạy được nữa trong phiên đó. Kết quả phần A trong Google Drive không bị ảnh hưởng.

TxGNN được viết cho DGL 0.5 và pandas 1.x; `txgnn_run.py` đã vá lỗi `DataFrame.append` của pandas 2. Phần này em **chưa chạy thử được** (máy của em không cài được DGL); nếu lỗi, thầy gửi em tệp `ERROR_txgnn_*.txt` trong thư mục kết quả.

Huấn luyện theo thông số trong README của TxGNN (pretrain 2 epoch, finetune 500 epoch); mỗi split khoảng 1–3 giờ trên A100.
""")
code("""
# B1. Cài torch 2.4 + DGL 2.4 + TxGNN, rồi Runtime > Restart session
!pip install -q torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
!pip install -q dgl -f https://data.dgl.ai/wheels/torch-2.4/cu121/repo.html
!pip install -q --no-deps TxGNN && pip install -q goatools
print('Xong. Bây giờ chọn Runtime > Restart session, rồi chạy ô B2.')
""")
code("""
# B2. Chạy TxGNN trên 2 split của pkg_ind (sau khi đã khởi động lại phiên)
import os, subprocess, torch, dgl
print('torch', torch.__version__, '| dgl', dgl.__version__, '| GPU', torch.cuda.is_available())
OUT = '/content/drive/MyDrive/dnfr_external_results' if os.path.exists('/content/drive/MyDrive') else '/content/dnfr_external_results'
os.makedirs(OUT, exist_ok=True)
%cd /content/dnfr-medical-kg
for s in range(2):
    res = f'{OUT}/txgnn_pkg_ind_seed{s}.json'
    if os.path.exists(res):
        print('đã có', res); continue
    sd = f'/content/splits/pkg_ind_s{s}'
    if not os.path.exists(f'{sd}/queries.json'):
        subprocess.run(['python', 'external/export_split.py', 'pkg_ind', str(s), sd], check=True)
    p = subprocess.run(['python', 'external/txgnn_run.py', sd, '/content/txgnn_data', res], capture_output=True, text=True)
    print(p.stdout[-1500:])
    if p.returncode != 0:
        print(p.stderr[-3000:]); open(f'{OUT}/ERROR_txgnn_pkg_ind_seed{s}.txt', 'w').write(p.stdout[-5000:] + p.stderr)
""")
code("""
# 11. Nén kết quả (chạy sau phần A, và sau phần B nếu có) để gửi lại (gồm cả tệp lỗi nếu có)
!cd {OUT}/.. && zip -qr /content/dnfr_external_results.zip $(basename {OUT})
from google.colab import files
files.download('/content/dnfr_external_results.zip')
""")
nb = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="A100"),
          kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")), nbformat=4, nbformat_minor=0)
json.dump(nb, open("DNFR_external_baselines_colab.ipynb", "w"), ensure_ascii=False, indent=1)
print("written", len(cells), "cells")
