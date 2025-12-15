#!/bin/bash

# Smart Turn WebUI 快速启动脚本

echo "=========================================="
echo "  Smart Turn WebUI 启动脚本"
echo "=========================================="
echo ""

# 检查是否安装了依赖
echo "检查依赖..."
pip list | grep -q flask
if [ $? -ne 0 ]; then
    echo "检测到缺少依赖，正在安装..."
    pip install -r requirements_webui.txt
    echo "依赖安装完成！"
else
    echo "依赖已安装 ✓"
fi

echo ""
echo "启动 WebUI 服务器..."
echo ""
echo "请在 VSCode 中转发端口 5000"
echo "然后在浏览器中访问: http://localhost:5000"
echo ""
echo "按 Ctrl+C 停止服务器"
echo "=========================================="
echo ""

# 启动服务器
python web_server.py
