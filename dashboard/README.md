# PARIS AIR LAB

**巴黎空气质量研究实验室** 用巴黎 2023 年的真实小时观测与冻结预测，展示从数据缺失、模型比较到残差修正的 E1–E5 研究。五页分别为研究总览、数据与插补、预测性能、残差学习和研究发现。所有资源随正式构建交付。

## 课堂启动

Windows PowerShell 中，从科研项目运行以下命令。已有的 `dist` 可以直接展示，安装 Node 依赖及重新转换数据均为开发步骤。

```powershell
cd D:\Projects\informer-lightGBM\dashboard
python -m http.server 4173 --bind 127.0.0.1 --directory dist
```

浏览器打开 **http://127.0.0.1:4173/**。按 Ctrl+C 关闭服务。可将整个 `dist` 复制到另一台电脑，通过该机任意静态 HTTP 服务器提供服务。页面采用 hash 路由，刷新或分享具体图表选择时无需配置服务器路由重写。

## 开发和构建

实测环境为 Windows、Node.js 24、npm 11；数据转换使用 Python 3.12、pandas 3.1、PyArrow 22、NumPy 2.4。浏览器验收使用本机 Chrome。首次安装开发依赖需要访问 npm，课堂只需浏览器及本地静态服务器。

```powershell
cd D:\Projects\informer-lightGBM\dashboard
npm install
npm run dev
```

开发地址默认为 **http://127.0.0.1:5173/**。有锁文件时可使用 `npm ci` 复现依赖。PowerShell 拦截 npm.ps1 时可使用 `npm.cmd`。

```powershell
npm run typecheck
npm run build
npm run preview
```

预览默认端口为 4173；已有 Python 服务占用该端口时可继续使用原服务，或指定 `npm run preview -- --port 4174`。构建会同步复制 `public/data`、题图及本地脚本至 `dist`。

## 数据更新与核验

从项目原位置运行。脚本以自身位置解析 `../outputs/dashboard_data`，Python 3.12 环境会识别本项目已有的 PyArrow 依赖目录。另一个 Python 环境可安装 `pandas numpy pyarrow`。若仅有数据压缩包，先将 `dashboard_data.zip` 解压，使其根目录位于 `outputs/dashboard_data`。

```powershell
python scripts/prepare_data.py
python scripts/validate_data.py
npm run build
```

转换读取冻结资产并更新 `public/data`、`docs/data_mapping.md`；验证独立读回已导出的 JSON 并输出 `docs/data_validation.json`。逐时预测按目标、方案及评价划分加载，采用完整小时网格；观测缺口为 null。MICE 表示五成员逐小时集成。在残差模型中，每个成员先截断至非负，再对五个预测求平均。

浏览器回归在静态服务运行期间从第二个 PowerShell 窗口执行 `node tests/browser.mjs`。可通过 `CHROME_PATH` 指定 Chrome 可执行文件，`DASHBOARD_URL` 指定本地服务地址。验收脚本刷新截图及浏览器实测记录。

## 约 70 秒的课堂路线

1. **研究总览 · 10 秒**　浏览研究规模和五条全年观测轨迹。点击 Skill 矩阵中的目标与模型，可进入对应预测。
2. **预测性能 · 30 秒**　默认 PM2.5、MICE 集成、测试集。滚轮或拖动滑块放大峰值，点击模型按钮调整候选曲线，点击排行榜查看该模型散点。缩放窗口只影响时序图。
3. **残差学习 · 30 秒**　点击收益条切换目标与基础模型，在架构图下展开修正演示，对照基础和最终预测。用 NO2 负向案例展示适用边界。其余两页支持现场答疑。

## 常见问题

- **双击 HTML 后看不到图表**　请通过本地 HTTP 服务打开地址，浏览器会限制 file 协议的模块及 JSON 读取。
- **某些小时没有点**　该目标在原始时刻缺测。实测曲线保留断点，评价指标只采用有效观测。
- **不同页面的比较范围**　E3 是 PM2.5 的 Informer 消融，E5 是事后基础模型替换。性能页默认完整测试集，也提供验证集；峰值图限定原来已保存的测试窗口。CO 数值保留源尺度，单位待确认。
- **曲线与榜单的默认选择**　首屏勾选四个模型以便投影辨认，其他模型可逐项添加。排行榜始终展示十个模型。
- **数据文件加载失败**　提示会列出失败路径。请完整复制 dist，确认 data 子目录与 index.html 同级，再通过本地地址刷新。

[二十图数据映射](docs/data_mapping.md) · [数据验证](docs/data_validation.json) · [开发记录](docs/development_report.md) · [验收报告](docs/acceptance_report.md) · [正式截图](docs/screenshots/)

