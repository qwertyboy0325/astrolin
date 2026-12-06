# astrolin

自研的深空影像引擎：直讀 Nikon Z8 14-bit NEF，全程 32-bit float scene-linear，不經商業軟體暗箱。以 Rust 撰寫。

## 目前狀態：Milestone 1（Raw CFA 直讀與物理校正）

```sh
cargo build --release

astrolin info light/*.NEF
astrolin master-bias -o master_bias.fits bias/*.NEF
astrolin master-flat -o master_flat.fits --bias master_bias.fits flat/*.NEF
astrolin calibrate   -o cal --bias master_bias.fits --flat master_flat.fits light/*.NEF
astrolin stats cal/*_cal.fits
```

- **輸入**：以 [rawler](https://crates.io/crates/rawler)（純 Rust）解出未去馬賽克的 Bayer CFA，轉成 f32。
  Z8 請用「無損壓縮」NEF；高效率（HE / HE\*）格式無法解碼。
- **校正**：`(light − dark|bias|黑位) ÷ 正規化 flat`，任何階段都不做 0 截斷。
  有 `--dark` 時用 dark（已內含 bias），否則用 `--bias`，都沒有就扣 metadata 黑位。
- **Master**：串流式平均，記憶體用量與張數無關。flat 的四個 CFA 位置各自正規化到中位數 1，
  平場光源的顏色不會污染 light 的白平衡。
- **輸出**：32-bit float CFA FITS（含 `BAYERPAT`、`ROWORDER=TOP-DOWN`），可直接丟進 Siril 與基準線比對。
- **驗收**：`stats` 逐 CFA 通道列出中位數、σ(MAD)、上下半邊 σ、負值比例、四角／中央亮度比。
  對稱高斯背景 → `σ_lo ≈ σ_hi`；暗角消除 → `corner/center ≈ 1`（需均勻背景，例如拿一張 flat 當 light 校正）。

## Roadmap

| | 內容 | 狀態 |
|---|---|---|
| M1 | Raw CFA 直讀、bias/dark/flat 校正（不截斷負值） | 完成，待實拍 NEF 驗證 |
| M2 | 星點偵測、FWHM／橢圓率篩片與權重、三角形不變量對齊 | |
| M3 | 分塊 Winsorized sigma-clipping 疊圖；Bayer Drizzle 或 GPU | |
| M4 | 背景曲面扣除、Arcsinh／GHS 保色拉伸、16-bit TIFF／OpenEXR 匯出 | |

基準對照組（Ground Truth）：同一批素材用 Siril → GraXpert → StarNet++ 跑一份，逐階段與本引擎輸出比對。

## 開發

```sh
cargo test    # 以合成感測器資料（暗角、入塵、固定圖樣偏壓、讀出雜訊）驗證校正數學與 CLI
```
