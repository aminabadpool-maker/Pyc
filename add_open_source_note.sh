#!/usr/bin/env bash
set -euo pipefail

HEADER_COMMENT='/*
 * Pyc - Open Source Project
 * Licensed under the MIT License (see LICENSE and NOTICE files).
 *
 * Anyone is welcome to use, copy, modify, add to, or trim parts of this code
 * however they like—and if you can help improve it or contribute, even better!
 */'

for src_file in "src/tensor.c" "src/ops.c"; do
    if [ -f "$src_file" ] && ! grep -q "Pyc - Open Source Project" "$src_file"; then
        cp "$src_file" "./.${src_file##*/}.bak"
        {
            printf '%s\n\n' "$HEADER_COMMENT"
            cat "$src_file"
        } > "${src_file}.tmp"
        mv "${src_file}.tmp" "$src_file"
        rm -f "./.${src_file##*/}.bak"
    fi
done

README_FILE="README.md"
if [ ! -f "$README_FILE" ]; then
    {
        echo "# Pyc"
        echo ""
        echo "پروژه **Pyc** یک کتابخانه و مجموعه‌مثال متن‌باز (Open Source) برای یادگیری و آزمایش گام‌به‌گام عملیات تانسوری و محاسبات یادگیری ماشین است."
        echo ""
        echo "## آزاد بودن و مشارکت (Open Source & Contribution)"
        echo ""
        echo "این پروژه **متن‌باز** است و تحت مجوز **MIT** منتشر شده است. هر کسی می‌تواند کدها را بردارد، تغییر بدهد، چیزی به آن اضافه کند یا هر طور که دوست دارد آن را کم و زیاد کند؛ و اگر کمکی هم بکند یا بهبودی بدهد، خیلی هم عالی و خوش‌آمد است."
        echo ""
        echo "برای جزئیات بیشتر به فایل‌های \`LICENSE\` و \`NOTICE\` مراجعه کنید."
        echo ""
        echo "## اجرا و تست"
        echo ""
        echo "در ترمینال داخل پوشه‌ی \`Pyc\` دستورهای زیر را اجرا کنید:"
        echo ""
        echo '```bash'
        echo "make test-all"
        echo "make examples"
        echo '```'
        echo ""
        echo "برای آشنایی ساده و خودمونی با مفاهیم پروژه می‌توانید فایل \`مثال گوسفندی.txt\` را هم ببینید."
    } > "$README_FILE"
elif ! grep -q "آزاد بودن و مشارکت" "$README_FILE"; then
    {
        echo ""
        echo "## آزاد بودن و مشارکت (Open Source & Contribution)"
        echo ""
        echo "این پروژه **متن‌باز** است و تحت مجوز **MIT** منتشر شده است. هر کسی می‌تواند کدها را بردارد، تغییر بدهد، چیزی به آن اضافه کند یا هر طور که دوست دارد آن را کم و زیاد کند؛ و اگر کمکی هم بکند یا بهبودی بدهد، خیلی هم عالی و خوش‌آمد است."
    } >> "$README_FILE"
fi

if make test-all && make examples; then
    make clean
    git add -A
    git commit -m "docs: add open-source and friendly contribution note in code and README"
    git push origin main
    git status -s
else
    for bak in ./.tensor.c.bak ./.ops.c.bak; do
        if [ -f "$bak" ]; then
            target="src/${bak#./.}"
            target="${target%.bak}"
            mv "$bak" "$target"
        fi
    done
    make clean || true
    echo "build/test failed"
    exit 1
fi
