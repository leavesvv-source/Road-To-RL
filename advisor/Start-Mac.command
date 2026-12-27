#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ ! -x runtime/bin/python3.14 ]; then
    read -r -p "请先把整个压缩包解压到一个文件夹，再运行。按回车键退出…"
    exit 1
fi
if ! runtime/bin/python3.14 -I -B -X utf8 app/start.py "$@"; then
    read -r -p "按回车键退出…"
fi
