# Pyc

A lightweight, C-native tensor and numerical compute library inspired by PyTorch—without Python overhead, hidden allocations, or heavy runtime magic.

## Why Pyc?
- **C-first memory control:** Caller-provided output buffers (`out`) in operations so you can reuse memory or control allocation lifetimes.
- **Zero-copy strided views:** `pyc_reshape` and `pyc_transpose` create views with `owns_data = 0` and updated strides, while `pyc_matmul`, `pyc_dot`, and `pyc_copy` respect tensor strides.
- **Strict C11:** Built cleanly with `-std=c11 -Wall -Wextra -Werror -O2`.

## Quick Start

```bash
make all && make clean
```

## Current API (`include/pyc.h`)
- **Allocation & Views:** `pyc_zeros`, `pyc_ones`, `pyc_reshape`, `pyc_transpose`, `pyc_free`
- **Operations:** `pyc_fill`, `pyc_copy`, `pyc_add`, `pyc_sub`, `pyc_mul`, `pyc_scale`, `pyc_axpy`, `pyc_dot`, `pyc_matmul`, `pyc_relu`, `pyc_sigmoid`, `pyc_tanh`
- **Reductions & Losses:** `pyc_sum`, `pyc_mean`, `pyc_mse`

## Examples (`examples/`)
- `linear_step.c`: Basic linear expression and step update with `pyc_matmul`, `pyc_sub`, and `pyc_scale`
- `mse_step.c`: Mean squared error loss and gradient-style step update
- `axpy_step.c`: `pyc_axpy` parameter update step
- `mlp_step.c`: Two-layer forward pass with `pyc_matmul`, `pyc_tanh`, `pyc_sigmoid`, and `pyc_mse`

## Why C over Python (and PyTorch)?

Pyc is not trying to replace the full PyTorch ecosystem or large-scale GPU training frameworks. Instead, it focuses on areas where pure C11 gives clear engineering advantages—especially on resource-constrained devices like a **Raspberry Pi**:

* **No interpreter or heavy runtime overhead:** There is no Python VM, dynamic dispatch per tiny operation, or hidden background runtime magic. What you write is close to what the CPU executes.
* **Explicit memory control & predictable lifetimes:** Callers pass output buffers (`out`) to operations and control allocation and `pyc_free(...)` lifetimes directly, avoiding surprise allocations inside tight loops.
* **Zero-copy strided views:** Operations like `pyc_reshape` and `pyc_transpose` create lightweight views (`owns_data = 0`) instead of needlessly duplicating memory when only layout/strides change.
* **Better fit for constrained hardware (like Raspberry Pi):** Smaller cache sizes, tighter RAM, and long-running edge tasks reward low overhead, careful memory reuse, and predictable behavior—without pulling in a massive runtime stack.
* **Full visibility into the math and data layout:** Every shape, stride, and step is right there in C11, making it ideal for learning how tensor engines work under the hood, experimenting with bare-metal/embedded ideas, or building compact custom compute pipelines.

## چرا Pyc؟ (مزایا و عملکرد در برابر پایتون خالص)

در محیط‌هایی که به جای مفسر سنگین و سربار آبجکت‌های پایتون، به **کنترل دقیق حافظه، بدون وابستگی خارجی و سرعت قابل پیش‌بینی** نیاز دارید، **Pyc** مزیت‌های مشخصی دارد:

* **سرعت بالا در عملیات سنگین نسبت به پایتون خالص:** حلقه‌های محاسباتی و ضرب ماتریس در **C11** با بهینه‌سازی کامپایلر (`-O2`) و بلاک‌بندی کش (`cache tiling`) اجرا می‌شوند و سربار مفسر و آبجکت‌های پویای پایتون را ندارند.
* **دقت عددی کنترل‌شده در کاهش‌ها (`double` accumulator):** توابع `pyc_sum`، `pyc_dot` و `pyc_mse` جمع میانی را با `double` انجام می‌دهند تا در آرایه‌های بزرگ، خطای گرد شدن `float` کاهش یابد و سپس خروجی را با دقت مشخص برگردانند.
* **مدیریت حافظه صریح و بدون نشت:** تخصیص و آزادسازی (`pyc_free`) در دست برنامه‌نویس است؛ داده‌ها در بافر پیوسته قرار می‌گیرند و برای لایه‌های زیرین یا سیستم‌های کم‌منبع قابل پیش‌بینی و قابل ممیزی هستند.
* **رفتار ایمن در ورودی‌های مرزی و خطا:** بررسی ورودی‌های `NULL`، عدم تطابق ابعاد (`shape`) و کدهای برگشتی صریح (`0` برای موفقیت و `-1` برای خطا) از کرش‌های ناگهانی جلوگیری می‌کند.

### نتایج بنچمارک واقعی روی سیستم (C11, `-O2`)

* **۱۰۰ بار زنجیره کاهش (`pyc_sum`، `pyc_mean`، `pyc_mse`، `pyc_dot`) روی `1,048,576` عنصر (~۴ مگابایت):** میانگین **`7.2104 ms`** به ازای هر تکرار با `non-finite=0` (`sum=-789600.0000`, `mean=-0.753021`, `mse=8085.9863`, `dot=245862512.0000`).
* **ضرب ماتریس `(512x512) x (512x512)`:** میانگین **`80.2712 ms`** به ازای هر اجرا (`non-finite=0`).

> **نکته فنی شفاف:** این مقایسه در برابر **پایتون خالص** است؛ اگر در پایتون از کتابخانه‌های مبتنی بر BLAS/SIMD مانند NumPy استفاده شود، برای ماتریس‌های بزرگ آن کتابخانه‌ها روتین‌های سطح پایین اختصاصی دارند. نقطه قوت **Pyc** سادگی، استقلال کامل در C11، کنترل دقیق حافظه و دقت انباشت است.

### نتایج تست ترکیبی سنگین (`200x` کاهش 1M + `512x512` پیوسته و TransB)

* **۲۰۰ بار زنجیره کاهش (`pyc_sum`، `pyc_mean`، `pyc_mse`، `pyc_dot`) روی `1,048,576` عنصر (~۸۳۸.۹ میلیون عملیات):** میانگین **`7.1836 ms/iter`** با `non-finite=0`.
* **ضرب ماتریس `(512x512)` پیوسته:** میانگین **`76.5608 ms/run`** برای `134.22M MACs/run` با `non-finite=0`.
* **مسیر اختصاصی `TransB` در `pyc_matmul`:** افزودن مسیر بلاک‌بندی‌شده با انباشت `double` برای حالتی که `B` ترانهاده (`sb0 == 1 && sb1 == k`) و `A` و `out` پیوسته هستند تا دسترسی به حافظه در حلقه داخلی پیوسته بماند.

## Quick Start & Tutorial

- Read `tutorial.txt` for short examples covering C11 tensor operations, safe Rust `Tensor` wrappers, `StepRunner` zero-allocation loops, and `TinyNet` presets.
- Run the C test suite with strict warnings:

make test && make clean

- Run both C and optional Rust test suites in one command:

make test-all && make clean

- Simple, plain-language cafe example: see `مثال گوسفندی.txt`.
- Note: The name `مثال گوسفندی.txt` comes from a lighthearted cafe story where friends asked for ultra-simple, no-jargon explanations—no offense intended.

## آزاد بودن و مشارکت (Open Source & Contribution)

این پروژه **متن‌باز** است و تحت مجوز **MIT** منتشر شده است. هر کسی می‌تواند کدها را بردارد، تغییر بدهد، چیزی به آن اضافه کند یا هر طور که دوست دارد آن را کم و زیاد کند؛ و اگر کمکی هم بکند یا بهبودی بدهد، خیلی هم عالی و خوش‌آمد است.

## چطور کمک کنیم؟

اینجا جای دست به آچار شدن و یادگیری است؛ هر طور که راحت‌ترید تغییر بدهید، چیزی اضافه کنید یا بخشی را کم و زیاد کنید:

1. مخزن را کلون یا دریافت کنید و روی شاخه‌ی خودتان تغییر بدهید.
2. کدها یا مثال‌ها را دستکاری کنید و با دستورهای زیر مطمئن شوید همه‌چیز سالم است:

```bash
make test-all
make examples
```

3. تغییرتان را با یک پیام کامیت روشن ثبت کنید و Pull Request یا تغییرتان را بفرستید؛ حتی یک مثال ساده یا یک تست کوچک هم کلی به بهتر شدن پروژه کمک می‌کند.
