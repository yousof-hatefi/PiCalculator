# Pi Studio — ماشین‌حساب π

رابط گرافیکی تیره و راست‌به‌چپ (PySide6) برای محاسبه‌ی ارقام π با سری **Chudnovsky** و حساب دقیق صحیح؛ موتور CPU با `gmpy2` و checkpoint ایمن، و یک بک‌اند اختیاری **GPU (CUDA/CuPy)** برای اهداف بزرگ.

> محاسبه‌ی هر رقم با کران خطای ریاضی تأیید می‌شود و خروجی به‌صورت اتمی همراه با متادیتای SHA-256 نوشته می‌شود.

## امکانات

- **رابط کاربری مدرن:** داشبورد تیره و RTL با ویجت‌های سفارشی `QPainter` (حلقه‌ی پیشرفت، خط زمانی مراحل، نمودار سرعت، متریک‌ها و گزارش رویدادها).
- **موتور CPU قابل‌اعتماد:** سری Chudnovsky + تقسیم دودویی متوازن، اجرا در پردازه‌ی جدا (رابط هرگز قفل نمی‌شود)، مرحله‌ی نهایی در پردازه‌ی فرزند.
- **توقف موقت / ادامه و checkpoint:** ذخیره‌ی دوروزه (`.ckpt`/`.prev`) با هدر نسخه‌دار و SHA-256، بازیابی خودکار از فایل خراب (قرنطینه‌ی `*.corrupt-*`)، ادامه‌ی محاسبه حتی پس از بستن و اجرای مجدد. توقف موقت استخر workerها را می‌بندد و ادامه آن‌ها را از نخستین بلوک باقی‌مانده بازمی‌سازد؛ checkpoint با خواندن جریانی، طول هدر محدود، سقف `block_terms=16384`، مُهر زمانی دقیق و SHA-256 اعتبارسنجی می‌شود.
- **توقف و ذخیره:** توقف تمیز، نگه‌داشتن checkpoint و امکان **ذخیره‌ی خروجی میانی** از ارقام تأییدشده در هر زمان (حتی حین محاسبه یا در حالت توقف موقت). ذخیره‌ی لغوشده یا ناموفق خروجی ناقص باقی نمی‌گذارد.
- **حالت نامحدود:** محاسبه تا زدن دکمه‌ی توقف، با بلوک‌های ثابت ۱۶۳۸۴ ترمی.
- **مدیریت منابع:** انتخاب تعداد worker (خودکار/دستی)، سقف مصرف RAM، بررسی پیش از اجرا (RAM کل/آزاد، فضای دیسک با احتساب حجم خروجی و متادیتای موجود، VRAM در حالت GPU) و توقف تمیز با ذخیره‌ی checkpoint در صورت رد شدن سقف حافظه.
- **بک‌اند اختیاری GPU:** ضرب‌های بزرگ با FFT (cuFFT)، جذر، تقسیم نیوتنی و ضرب نهایی روی کارت NVIDIA؛ بدون checkpoint/توقف موقت/حالت نامحدود (stateless) و فقط از سورس. هدف و `block_terms` پیش از بررسی دسترسی GPU اعتبارسنجی می‌شوند، توقف، نوشتن خروجی را نیز لغو می‌کند و تخمین دیسک حجم فایل‌های موجود را در نظر می‌گیرد.
- **خروجی ایمن:** نوشتن اتمی، تکه‌تکه و تراکنشی (ابتدا متادیتا، سپس بدنه؛ بازگردانی در صورت خطا یا لغو)، متادیتای `.meta.json` شامل تعداد ارقام، SHA-256، زمان‌ها، تعداد worker و مشخصات اجرا، و پاک‌سازی فایل‌های موقت دقیقِ همان خروجی.
- **خودآزمون:** `--smoke-test`، `--self-test [digits]` و `--self-test-gpu [digits]`.

## نصب و اجرا (ویندوز ۱۰/۱۱)

پیش‌نیاز: Python 3.11 یا 3.12 (۶۴ بیتی).

```bat
pip install -r requirements.txt
python pi_app.py
```

خروجی پیش‌فرض در `C:\Users\<نام شما>\PiDigits\pi_<تعداد ارقام>.txt` است و checkpointها با نام `progress_<target>.ckpt` (یا `progress_max.ckpt` برای حالت نامحدود) در همان پوشه ذخیره می‌شوند.

### ساخت فایل اجرایی CPU

```bat
build_exe.bat
```

خروجی: `dist\PiCalculator.exe` (تک‌فایل، بدون نیاز به نصب پایتون روی سیستم مقصد). این نسخه‌ی exe **فقط CPU** است و CuPy/CUDA را همراه ندارد؛ در صورت انتخاب GPU پیام راهنمای فارسی نمایش داده می‌شود و رفتار CPU بدون تغییر است.

```bat
dist\PiCalculator.exe --smoke-test
dist\PiCalculator.exe --self-test 5000
```

### حالت GPU (اختیاری، فقط از سورس)

نیازمند کارت NVIDIA با درایور سازگار با CUDA 12 (برای اهداف ۵۰M+ حدود ۸ گیگابایت VRAM پیشنهاد می‌شود):

```bat
pip install -r requirements-gpu.txt
python pi_app.py
python pi_gpu.py 1000000 --out pi_1000000.txt
python pi_app.py --self-test-gpu 1000000
```

نکات GPU:

- حالت GPU **stateless** است: checkpoint، pause/resume، ذخیره‌ی خروجی میانی و حالت نامحدود ندارد. دکمه‌ی «توقف» پردازه را متوقف می‌کند و پیشرفت ذخیره نمی‌شود.
- اندازه‌ی FFT بر اساس VRAM آزاد (`nvidia-smi`) و با سقف `2^26` انتخاب می‌شود؛ با متغیر محیطی `PI_GPU_MAX_FFT_LOG2` (۱۸ تا ۲۶) قابل محدودکردن است و این متغیر در هر فراخوانی دوباره خوانده می‌شود.
- هدف حداکثر `999,999,999,999` رقم است؛ ورودی‌های غیرصحیح یا خارج از بازه پیش از بارگذاری CuPy و اجرای worker رد می‌شوند. توقف حین نوشتن، خروجی ناقص را پاک می‌کند.
- اجرای هم‌زمان با برنامه‌های سنگین GPU (مثل سرورهای LLM) می‌تواند باعث paging و کندی شدید شود.
- اگر CUDA/CuPy نصب نباشد، حالت GPU غیرفعال می‌ماند و حالت CPU بدون تغییر کار می‌کند.

## تست‌ها

```bat
pip install -r requirements-dev.txt
python -m pytest -q
python pi_app.py --self-test 5000
```

- مجموع **۲۹۴ تست** (CPU، رابط offscreen، checkpoint، ریاضیات، GPU) — تست‌های GPU در صورت نبود CUDA/CuPy به‌صورت خودکار رد می‌شوند. این مجموعه شامل تست‌های بازگشتی ۱۵ باگ بازبینی نهایی است (چرخه‌ی عمر worker و والد، توقف/ادامه‌ی استخر، تراکنش خروجی و لغو، سخت‌گیری checkpoint، پیش‌بررسی دیسک، اعتبارسنجی GPU، پاک‌سازی probe و بستن پنجره حین ذخیره).
- تست ریاضیات، خروجی ۱ میلیون رقمی را با فایل مرجع `reference/pi_1000000.txt` مقایسه می‌کند.
- گردش‌کار آماده‌ی CI (GitHub Actions) برای `windows-latest` در `ci/github-actions-windows.yml` قرار دارد؛ برای فعال‌سازی، آن را به `.github/workflows/ci.yml` منتقل کنید (نیازمند دسترسی `workflow` در توکن انتشار).

## بنچمارک

سیستم اندازه‌گیری: Windows 11، Core i5-12400F (۶ هسته‌ی فیزیکی / ۱۲ منطقی)، ۲۳٫۸ گیگابایت RAM، RTX 5050 8GB، Python 3.12، gmpy2 2.3.2، CuPy 14.3.0 / CUDA 12.9. اعداد GPU تحت بار هم‌زمان یک پردازه‌ی `llama-server` (اشغال ۶ تا ۷ گیگابایت VRAM) گرفته شده‌اند و محافظه‌کارانه‌اند.

| ارقام | CPU (gmpy2) | GPU (CUDA/CuPy) | تأیید |
|---:|---:|---:|---|
| ۱٬۰۰۰٬۰۰۰ | ۰٫۹۰ s | ۱٫۷۸ s | تطابق کامل با مرجع |
| ۱۰٬۰۰۰٬۰۰۰ | ۶٫۲۱ s | ۶٫۸۲ s | ۱٬۰۰۰٬۰۰۲ کاراکتر اول دقیق + SHA-256 |
| ۵۰٬۰۰۰٬۰۰۰ | ۴۹٫۸۱ s | ۳۷٫۶۲ s | ۱٬۰۰۰٬۰۰۲ کاراکتر اول دقیق + SHA-256 |
| ۱۰۰٬۰۰۰٬۰۰۰ | ۹۵٫۸۲ s | ۸۵٫۳۰ s | ۱٬۰۰۰٬۰۰۲ کاراکتر اول دقیق + SHA-256 |

در اهداف کوچک، GPU به‌دلیل سرباره‌ی راه‌اندازی FFT و کارهای CPU (برگ‌های gmpy2 و تبدیل اعشاری) کندتر است؛ در ۵۰M و ۱۰۰M سریع‌تر می‌شود. خروجی خام در `docs/benchmark_phase3.json` و `docs/benchmark_gpu.json` است.

## ساختار پروژه

| فایل | نقش |
|---|---|
| `pi_app.py` | رابط گرافیکی PySide6، کنترل‌ها، رویدادها و خودآزمون‌ها |
| `app_controller.py` | منطق بدون Qt: تجزیه‌ی ورودی فارسی/عربی، preflight و ماشین حالت |
| `pi_engine.py` | موتور CPU: worker، بلوک‌ها، checkpoint، مرحله‌ی نهایی |
| `pi_math.py` | سری Chudnovsky، تقسیم دودویی، کران خطا و استخراج تأییدشده‌ی ارقام |
| `pi_checkpoint.py` | checkpoint نسخه‌دار، اعتبارسنجی و بازیابی |
| `pi_io.py` | نوشتن اتمی خروجی و متادیتا |
| `pi_gpu.py` | موتور اختیاری GPU (CuPy/cuFFT)، worker و CLI |
| `ui_widgets.py` / `ui_theme.py` / `ui_services.py` | ویجت‌های سفارشی، تم و سرویس‌های پس‌زمینه |
| `hardware.py` | تشخیص CPU/RAM/GPU |
| `rthook_gmpy2.py` | runtime hook سازگاری gmpy2 برای PyInstaller |
| `tests/` | تست‌های خودکار (pytest) |
| `benchmarks/` | ابزارهای بنچمارک و مرجع مستقل AGM |
| `docs/` | گزارش‌های فاز ۲/۳/۴ و خروجی خام بنچمارک‌ها |
| `ci/` | گردش‌کار آماده‌ی GitHub Actions برای فعال‌سازی CI |
| `reference/pi_1000000.txt` | یک میلیون رقم مرجع برای اعتبارسنجی |

## مستندات بیشتر

- [راهنمای فارسی نصب و اجرا (README_FA.txt)](README_FA.txt)
- [گزارش فاز ۳ — رابط کاربری، موتور و بسته‌بندی](docs/phase3_report_fa.md)
- [گزارش فاز ۴ — بک‌اند GPU](docs/phase4_gpu_fa.md)
- [گزارش فاز ۲](docs/phase2_report_fa.md)

## English summary

**Pi Studio** is a dark, RTL PySide6 desktop app that computes π to millions of digits using the Chudnovsky series with certified digit extraction. The CPU backend (`gmpy2`, multi-process balanced binary splitting) supports crash-safe checkpoints, pause/resume, partial-output saving, unlimited mode and atomic output with SHA-256 metadata. An optional stateless CUDA/CuPy backend accelerates large multiplications with cuFFT and runs the final phases on the GPU; it is source-run only (the frozen CPU exe does not bundle CUDA). Run `python -m pytest -q` for the 294-test suite.

## مجوز

MIT — به فایل [LICENSE](LICENSE) مراجعه کنید.
