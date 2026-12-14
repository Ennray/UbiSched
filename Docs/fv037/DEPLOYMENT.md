# FV037训练代码同步与云端使用

本分支将2026年12月11日实际运行的FV037源码补入UbiSched仓库。它保存原始运行配置和验证选中的权重，没有更改调度算法或声称取得新的训练成绩。

## 与main的差别

核对基准为main提交a7c4c82c24f29cbffaa005d8a840ea3f16c1ee54，日期2026年11月18日。FV037使用的37个ubisched基础Python模块与该提交逐字节一致，差别集中在实验层。新增的内容包括官方MAPPO依赖快照、TR023至TR037的必要训练及模型适配代码、22项业务配置、业务奖励和完成率统计、五候选比较、能耗估算、正式结果摘要及选中权重。

原仓库的根目录ubisched和历史AirSim程序保持原样。最新数值训练入口是run_fv037.py或FV037目录中的civil_train.py。根目录原train_mappo_baseline.py和python -m ubisched的旧入口不等于FV037流程。不要因仓库已同步，就把新权重直接交给旧UE执行器。

FV037的110份运行时Python源码与用户正式结果中的runtime_source_sha256一致。模型和配置另有哈希核对。SOURCE_PACKAGE_MANIFEST.json保留原始分发包的清单，包含本次未带入的CPU小规模训练产物，当前安装文件以docs/fv037/SYNC_MANIFEST.json为准。

## 权重和结果

model/FV031_GPU_best.pt是训练初始化文件，model/FV037_selected_best.pt是本轮验证选出的best.pt。后者仍保留迁移初始Actor，因为本轮512回合训练没有超过初始模型。它不是512回合末轮last.pt。不要将同期存在的模型文件混用。

正式结果摘要在FV037目录的records/formal_20261211。完整分析在docs/fv037/FV037_result_review.md。64个正式场景中完整方法按期完成率80.11%，EFT为79.90%，EDF为71.80%。完整方法时延170.29秒，EFT为167.75秒。无人机能耗是未标定估算，完整方法390.81 kJ，EFT为417.49 kJ。此轮未连接UE，也没有验证天气适应或目标识别正确性。

原始完整结果ZIP仍应另行保留。本分支不重复提交其全部逐项记录、每轮验证文件和中间模型，也不包含UE工程、检测权重及本地Python环境。已有main历史中可能已包含环境和大文件，本次不会清除历史或重写提交。

## 使用已有华为云环境

以下假设已激活装好PyTorch CUDA的ubisched环境。在仓库根目录运行，不要在FV037子目录运行根目录入口。没有安装包时先补NumPy，不替换已经配置好的CUDA版PyTorch。

```bash
python -m pip install -r requirements-fv037.txt
python -c "import torch,numpy; print(torch.__version__); print('CUDA', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python run_fv037.py check
python run_fv037.py review --device cuda --cases 4 --output outputs/fv037_cloud_review_01
```

check在CPU检查数据结构、任务依赖、固定发布时间、权重扩展等。review加载已选权重，在开发场景比较完整方法、无Actor控制、直接Actor、EDF及EFT，不进行训练，也不重复正式测试。它用于验证代码和模型在云端可运行，不用于宣称新的正式成绩。输出目录必须是新的，避免覆盖已有结果。

需要实际检查PPO训练能否运行时可再执行短训练。

```bash
python run_fv037.py smoke --device cuda --output outputs/fv037_cloud_smoke_01
```

smoke只运行8回合及小规模开发评估，不能代替正式训练。本分支未在用户华为云账号内实际执行这些命令，云端兼容性应以返回结果为准。新的数值训练仍有大量CPU环境推演，GPU利用率不持续100%不等于未使用GPU。

仅为了复现历史FV037训练时，可显式运行以下命令。它使用已经看过的固定测试集，不能作为后续算法修改的新正式比较。

```bash
python run_fv037.py train --reproduce-historical-test --device cuda --episodes 1024 --teacher-episodes 128 --imitation-epochs 48 --seed 71 --output outputs/fv037_historical_reproduction_01
```

后续算法优化先在训练集、验证集和开发集上选择，再设置新的未参与调参的正式场景。当前分支用于保存和部署已知实验版本，没有自动执行训练，也没有自动开启云资源。
