# UbiSched完整云端训练项目

本包包含根目录UbiSched源码及FV037实验，可以解压到一个新目录，直接安装和运行数值训练，不需要先下载旧GitHub仓库或套用上一份增量包。

## 项目内容

| 位置 | 内容 |
|---|---|
| ubisched/ | 根目录完整37个Python基础模块，包括任务资源图、环境、基础模型和执行接口 |
| scripts/、configs/、tests/ | 原项目脚本、配置和基础检查 |
| iSSROS/、plugins/ | 原仓库的C++资源框架与插件源码，FV037数值训练不需要编译它们 |
| FV037_22_Business_Scheduling_20261211/ | 最新三机五区22项业务实验，含110份实际运行Python源码及全部必要依赖 |
| FV037_22_Business_Scheduling_20261211/model/ | 初始化模型及本轮验证选中的FV037模型 |
| docs/fv037/ | 正式结果分析、部署说明、配置和源码校验记录 |
| run_fv037.py | 从项目根目录启动最新实验的跨平台入口 |

本包基于原main提交a7c4c82c24f29cbffaa005d8a840ea3f16c1ee54和已准备的FV037提交7117f0d3f9db411b40654acec37c51739b07a0ac。根目录37个UbiSched模块与实验冻结依赖中的对应模块逐字节一致。实验保留自己的冻结副本，是为了保证历史结果可复现。FV037当前加载的是该冻结副本；以后只修改根目录ubisched不会自动改变FV037训练，修改训练使用的模块时需要明确同步版本。

本包提供云端数值训练需要的完整项目，不是旧仓库所有历史数据的备份。它没有打入旧AirSim采集图像、日志、旧light_mappo训练产物、UE工程、本地虚拟环境和Git历史。所需FV037权重及其冻结依赖权重均已包含。更早的TR/FV独立实验包不逐一收集，本包以最近已核对的FV037训练为准。

## 在云端运行

将压缩包上传云端并解压。进入解压出来的UbiSched目录，确认同一层能看到ubisched、FV037_22_Business_Scheduling_20261211、pyproject.toml和run_fv037.py。

继续使用此前配置好CUDA版PyTorch的Python环境。如果沿用/root/venvs/ubisched，可以先执行source /root/venvs/ubisched/bin/activate。下面的命令不安装或替换Torch，避免改变已有CUDA环境。

```bash
python -m pip install -r requirements-cloud.txt
python -m pip install -e .
python -c "import torch, numpy, ubisched; print('torch', torch.__version__); print('CUDA', torch.cuda.is_available()); print('ubisched', ubisched.__file__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python run_fv037.py check
```

确认检查通过后，先运行两个开发场景的模型比较。

```bash
python run_fv037.py review --device cuda --cases 2 --output outputs/cloud_review_01
```

review加载FV037_selected_best.pt，比较完整方法、无Actor控制、直接Actor、EDF和EFT。它不更新权重，不使用正式测试集，也不连接UE。

再用8回合短训练检查云端是否能采样和完成PPO更新。

```bash
python run_fv037.py smoke --device cuda --output outputs/cloud_smoke_01
```

smoke会实际训练，但只是运行兼容性检查，不能把它当作充分训练或论文正式结果。各输出目录需要使用新的名称。若CUDA不可用，程序会报错，不会偷偷切成CPU运行。

## 正式训练与复现的区别

本包已经包含12月11日那轮训练的选中模型和结果摘要。它执行512回合、64次PPO更新，最后仍保留迁移初始Actor。代码完整并不表示本轮训练已经获得更优策略。

原正式测试103740000至103740063已经用于比较。若只是复现历史实验，可以显式运行下面的命令。

```bash
python run_fv037.py train --reproduce-historical-test --device cuda --episodes 1024 --teacher-episodes 128 --imitation-epochs 48 --seed 71 --output outputs/fv037_reproduction_01
```

这不属于新方法的独立正式测试。后续奖励、网络或候选选择有修改时，先用训练、验证、开发场景判断，再为最终比较预留新的测试场景。下一轮具体训练方案尚未在本包中更改，避免把单纯迁移到云端混同于算法优化。

云端只运行数值调度，不需要启动UE、AirSim或YOLO。原型接口源码已经包含在ubisched/integration中，但新权重与旧实飞执行器的直接兼容性没有在本包中宣称或验证。

## 手动上传GitHub分支

在你现有的UbiSched Git仓库新建experiment/fv037-20261214分支。把本包UbiSched文件夹里面的内容按目录合并到仓库根目录，根目录应直接看到ubisched，而不是再套一层UbiSched目录。

如果本机同名源码有自己的修改，先保留副本，再合并本包。确认内容后可按以下路径提交。

```powershell
git add -- .gitattributes .gitignore README.md CLOUD_SETUP.md CLOUD_SOURCE_MANIFEST.json requirements-cloud.txt requirements-fv037.txt pyproject.toml uv.lock run_fv037.py ubisched scripts configs tests models iSSROS plugins Docs docs tools FV037_22_Business_Scheduling_20261211 Makefile arm_toolchain.cmake config.ini
git diff --cached --stat
git commit -m "Add complete UbiSched cloud training project with FV037"
git push -u origin experiment/fv037-20261214
```

原仓库已存在的大文件不会因为复制这个源码包自动从Git历史中删除，本次不处理历史清理。你也可以先直接把完整ZIP上传华为云运行，不必等待GitHub上传。

## 本完整包的独立检查

已在本完整项目目录完成可编辑安装，FV037的8项检查全部通过。根目录任务图、资源图、匹配矩阵和调度环境的23项基础检查通过。110份运行源码摘要一致，37个根目录基础模块与冻结副本一致。检查环境为Python 3.12、PyTorch 2.6.0 CPU；用户华为云GPU的实际运行仍以云端结果为准。
