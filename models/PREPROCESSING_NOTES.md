# Catatan preprocessing model klasifikasi sampah

Model: mobilenetv2 | TFLite: fp16 | QUICK_TEST: False

## Input
- Bentuk: (1, 224, 224, 3), dtype float32, urutan kanal RGB.
- Rentang nilai piksel: 0..255. JANGAN dibagi 255 dan jangan dinormalisasi lagi. Normalisasi sudah ada di dalam model.
- Resize: pertahankan aspect ratio, tambahkan padding PUTIH sampai 224x224 (tidak diregangkan).

```python
from PIL import Image, ImageOps
import numpy as np
img = ImageOps.pad(Image.open(path).convert("RGB"), (224, 224),
                   method=Image.Resampling.LANCZOS, color=(255, 255, 255))
x = np.asarray(img, dtype=np.float32)[None]   # 0..255
```

## Output
- Vektor softmax 5 elemen, urutan sama dengan labels.json:
  0=organik, 1=B3, 2=anorganik_daur_ulang, 3=anorganik_lainnya, 4=residu
- Confidence = nilai maksimum vektor tersebut.

## Catatan
- Class weight hanya dipakai saat training. Metrik dihitung tanpa bobot.
- Latensi diukur di CPU Colab (2 core, 1 gambar per inferensi); ukur ulang di perangkat target.
- Deduplikasi Orang 1 hanya menangkap file identik byte-per-byte. Gambar yang mirip tetapi berbeda
  kompresi bisa berada di train dan test sekaligus, sehingga akurasi test bisa terlihat lebih tinggi dari kondisi nyata.
