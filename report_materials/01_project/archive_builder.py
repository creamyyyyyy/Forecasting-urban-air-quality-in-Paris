"""Run from project root with python -B. Archive metadata and existing evidence only."""
import ast, csv, hashlib, io, json, os, re, subprocess, sys, zipfile, platform, ctypes, importlib.metadata, collections, struct
from pathlib import Path as P
sys.path.insert(0,'.stage2-deps/cp312')
import pyarrow.parquet as pq
from numpy.lib import format as npfmt
R=P('report_materials')
Z=P('report_materials.zip')
if Z.exists(): raise SystemExit('destination exists')
A,B,C,D,E,F,G,H,I='01_project 02_data 03_methods 04_results 05_validation 06_reproducibility 07_code 08_dashboard 09_ai_contribution'.split()
O='outputs/'
S=O+'stage8_final/'
Q=O+'stage8_5_e4/'
T=Q+'final/'
N=O+'stage9_analysis/five_pollutants/'
L=O+'stage9_5_e5_lstm_lightgbm/'
M='partner_delivery/pm2-5-mean-mice-e1-mean-15/outputs/'
U='unavailable'
def rd(p):return P(p).read_text('utf-8-sig')
def js(p):return json.loads(rd(p))
def rows(p):return list(csv.DictReader(io.StringIO(rd(p))))
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
sources={}
ops={}
def put(path,data,source,op='提取整理'):
 p=R/path
 p.parent.mkdir(parents=True,exist_ok=True)
 if isinstance(data,str):data=data.encode()
 if p.suffix not in ['.png','.jpg']:
  old=data
  data=re.sub(rb'(?i)(?:[a-z]:[\\/]+users|/home|/Users)([\\/]+)([^/\\\r\n\t "\']+)',lambda m:b'USER_HOME',data)
  data=re.sub(rb'(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b',b'REDACTED_EMAIL',data)
  if data!=old:op+='·隐私替换'
 p.write_bytes(data)
 sources[path]=str(source)
 ops[path]=op
def cp(x,y):
 x=P(x)
 put(y,x.read_bytes(),x.as_posix(),'复制')
def table(path,heads,values,source):
 buf=io.StringIO(newline='')
 w=csv.writer(buf)
 w.writerow(heads.split() if isinstance(heads,str) else heads)
 w.writerows(values)
 put(path,buf.getvalue().encode('utf-8-sig'),source)
def extract(x,y,condition):
 a=rows(x)
 sub=[r.values() for r in a if condition(r)]
 assert sub,x
 table(y,list(a[0]),sub,x)
skip={'.git','.stage2-deps','.stage4-deps','node_modules','__pycache__','.venv','venv','.pytest_cache','.mypy_cache','.idea','.vscode','.codex','.aws','.agents','report_materials','bootstrap_cache','dist','.cache','.ruff_cache'}
def scan():
 for root,ds,fs in os.walk('.'):
  ds[:]=sorted(d for d in ds if d not in skip and not d.startswith('.'))
  for f in sorted(fs):
   p=P(root)/f
   if f.startswith('.') or p==Z or p.suffix in ['.pyc','.lock','.pem','.key','.env'] or re.search('credential|secret|password|token',f,re.I):continue
   yield p.as_posix()
files=list(scan())
initial={f:(P(f).stat().st_size,P(f).stat().st_mtime_ns) for f in files}
def purpose(f):
 for a,b in [('最终汇报素材','历史九模型汇报副本'),('smoke','小样本验证，排除正式统计'),('verification','伙伴核验'),('audit','审计与完整性'),('validation','验证与复核'),('reconciliation','复算与一致性'),('freeze','历史冻结指纹'),('manifest','产物清单与追溯'),('fold_bound','折时间边界'),('checkpoint','模型与预处理检查点'),('raw/','原始发布'),('observed_mask','原始可见观测掩码'),('processed','小时清洗序列'),('imput','插补与恢复评价'),('prediction','逐点预测'),('features','监督输入与样本'),('bootstrap','块重采样'),('importance','特征贡献'),('residual','残差学习'),('peak','峰值与分层'),('stacking','堆叠机制'),('ensemble','集成分析'),('training','训练记录'),('metrics','误差指标'),('summary','汇总'),('dashboard/public','前端静态资产'),('dashboard_data','图表数据交付'),('dashboard','网站实现与文档'),('visualization','可视化留存'),('test','测试用例'),('configs','参数配置'),('references','参考文献'),('logs/','运行日志'),('oof','折外预测'),('preflight','预检'),('tasks/','训练任务产物'),('src/','算法实现'),('scripts/','执行与发布入口')]:
  if a in f:return b+' / '+P(f).stem
 return P(f).stem+' / '+{'.md':'文档','.pt':'网络权重','.joblib':'拟合对象','.log':'日志','.json':'结构化记录','.csv':'结果或索引','.parquet':'列式明细','.zip':'历史交付包'}.get(P(f).suffix,'项目资产')
def module(f):return '/'.join(f.split('/')[:2]) if f.count('/')>1 else f.split('/')[0] if '/' in f else 'root'
table(A+'/file_inventory.csv','relative_path file_type size_bytes module purpose',((f,P(f).suffix[1:],initial[f][0],module(f),purpose(f)) for f in files),'项目文件系统·排除清单见 README')
tree=sorted(set('/'.join(f.split('/')[:min(3,f.count('/'))]) for f in files if '/' in f and '最终汇报素材/' not in f and 'smoke/' not in f))
tree=sorted(set('/'.join(t.split('/')[:i]) for t in tree for i in range(1,len(t.split('/'))+1))|{'outputs/最终汇报素材'})
put(A+'/project_overview.md','''# 基于MICE多重插补与异构残差学习的城市多污染物短期浓度预测研究——以巴黎为例

## 封版成果与调用关系
路径相对于原工程。统一参数 configs/core.yaml。scripts/ 下的数字前缀对应实际文件，07_code 保持路径。封版依据为交付回执、验收文档与用户说明，Git 仅覆盖早期提交。

|范围|执行入口与配置依据|主要产物（outputs 下）|
|---|---|---|
|来源与处理|01_inspect_data.py → quality_audit.py，02_preprocess_data.py → stage2.py|data_audit，另写 data/processed，再到 imputation/run_config.json|
|E1 人工恢复|03_evaluate_imputation.py 与同一 run_config|imputation，stage8_final/e1_*|
|E2 PM2.5|04_build_features.py → features/summary.json，伙伴 e2_baselines/reproduce/train.py 与 08_core_formal.py，10_validate_core.py、11_validate_final.py|partner_delivery 下的 e2_baselines，core_formal → stage8_core → stage8_final|
|E3 消融|08_core_formal.py、core_formal_models.py，core_formal/preparation/task_list.csv|stage8_final/e3_ablation.csv，共用 E2 的 A1/A3|
|E4 四目标扩展|13_stage8_5_e4.py、e4_models.py 和 partner_delivery/reproduce，14_validate_e4_final.py，core/task_list.csv 与目标 configs|stage8_5_e4/core → final 并入 PM2.5，九模型有条件通过|
|Stage9 机制与统计|15_stage9_analysis.py、s9_*.py，analysis_config.json|stage9_analysis/five_pollutants，九模型。旧 PM2.5 分析在其父目录|
|E5 基础模型替换|16_e5_lstm_lightgbm.py、e5_publish_target.py、e5_final_analysis.py、e5_final_delivery.py，preflight 与 experiment_matrix.csv|stage9_5_e5_lstm_lightgbm/results、analysis、integrated，验收 passed|
|网站|dashboard/scripts 内准备、校验脚本，dashboard/src，package-lock.json|dashboard_data → dashboard/public/data → dashboard/dist，验收与截图见 dashboard/docs|

05–07 为早期实现与验证入口。预测依赖未插补标签及按折生成的特征；残差树依赖历史折外预测。分析只消费冻结结果，网站读取整理后的本地数据。任务书、早期 smoke、准备阶段计划不能代替正式验收。历史最终汇报素材按九模型版本使用。

## 目录摘录（深度至三级，省略 smoke 和镜像子树）
~~~text
'''+'\n'.join('  '*x.count('/')+x.split('/')[-1]+'/' for x in tree)+'\n~~~\n','file_inventory.csv、configs/core.yaml、docs/、dashboard/README.md')
print('inventory',len(files),flush=True)
# Storage metadata, no model loading
def meta(f):
 p=P(f);ext=p.suffix
 if ext=='.parquet':
  a=pq.ParquetFile(f)
  return a.metadata.num_rows,len(a.schema_arrow),a.schema_arrow.names
 if ext=='.csv':
  with open(p,encoding='utf-8-sig',newline='',errors='replace') as h:
   it=csv.reader(h);head=next(it,[])
   raw=f.startswith('data/raw/')
   return sum(1 for row in it if row)+int(raw),len(head),['col'+str(i+1) for i in range(len(head))] if raw else head
 if ext=='.npz':
  ar=[]
  with zipfile.ZipFile(p) as z:
   for name in z.namelist():
    with z.open(name) as h:ar.append((name[:-4],(npfmt.read_array_header_1_0 if npfmt.read_magic(h)==(1,0) else npfmt.read_array_header_2_0)(h)[0]))
  return ar[0][1][0] if ar[0][1] else U,U,[str(k)+str(v) for k,v in ar]
 if ext=='.json':
  a=js(f)
  if isinstance(a,list):
   h=list(a[0]) if a and isinstance(a[0],dict) else []
   return len(a),len(h) or U,h
  if isinstance(a,dict):return U,len(a),[str(k)+(f'[{len(v)}]' if isinstance(v,list) else '') for k,v in a.items()][:30]
 if ext in ['.log','.jsonl']:
  with open(f,'rb') as h:return sum(1 for l in h),U,['日志行']
 return U,U,['序列化对象，不反序列化' if ext in ['.pt','.joblib'] else '非表格附件']
def flow(f):
 for a,b,c in [('data/raw/','Zenodo v1','01_inspect_data'),('data/processed/','Raw_DATA.csv','stage2、监督样本'),('dashboard/public/','outputs/dashboard_data','dashboard/src'),('dashboard_data/','冻结实验与分析，详原 manifest','dashboard/scripts'),('stage9_5','E4、原 LSTM、A3 与 E5 折外任务','E5 汇总/网站'),('stage9_analysis','冻结 E1–E4','机制分析与展示'),('stage8_5_e4/final','E4 core + partner_delivery + stage8_final','Stage9/E5'),('stage8_5','清洗表、插补与目标样本','E4 合并'),('stage8_final','E1 + stage8_core + 伙伴基线','E4'),('stage8_core','core_formal','stage8_final'),('imputation/','清洗表与观测掩码','E1、04_build_features'),('outputs/features/','六版插补、清洗标签','正式模型'),('partner_delivery/','共享输入与伙伴端脚本','E2/E4 基线与合并'),('data_audit','发布文件','清洗与核查')]:
  if a in f:return b,c
 return '处理数据/阶段任务','预测、验收或追溯'
storage=[];errors=[]
for f in files:
 p=P(f)
 if not f.startswith(('outputs/','data/','partner_delivery/','dashboard/public/data/')) or 'smoke' in f or '最终汇报素材' in f or p.suffix not in '.csv .parquet .npz .joblib .pt .json .log .jsonl .docx .xlsx'.split():continue
 if p.suffix=='.json' and '/tasks/' in f and p.stem in ['state','manifest','complete']:continue
 try:n,k,h=meta(f)
 except Exception as e:errors.append((f,str(e)[:80]));n=k=U;h=[]
 candidates=[x for x in 'run_id experiment_id target_pollutant target model_name model_variant imputation_id split scenario variable fold_id epoch timestamp target_timestamp time feature_name metric comparison_id block_hours'.split() if x in h]
 key=' + '.join(candidates) or ('col2' if f.startswith('data/raw/') and k==12 else ('样本序号对应 samples' if p.suffix=='.npz' else U))
 storage.append([p.stem,f,p.suffix[1:],initial[f][0],n,k,', '.join(h[:24]) or U,key,purpose(f),*flow(f)])
table(B+'/data_storage_summary.csv','asset_name actual_path format size_bytes rows columns main_fields key_candidate purpose upstream downstream',storage,'项目文件元数据、表头、Parquet footer、NPZ 数组头')
print('storage',len(storage),'errors',len(errors),errors[:2],flush=True)


for f in files:
 if f.startswith('outputs/data_audit/') and '/smoke/' not in f or f in ['outputs/imputation/run_config.json','outputs/features/summary.json','outputs/features/mean/manifest.json','outputs/features/mice_01/manifest.json',T+'pollutant_sample_counts.csv']:
  cp(f,B+'/'+f.removeprefix(O))
raw=js(O+'data_audit/source_check.json')['files']
table(B+'/raw_files.csv','file bytes sha256 published_md5 md5',([x['file'],initial['data/raw/'+x['file']][0],sha('data/raw/'+x['file']),x['published_md5'],x['md5']] for x in raw),O+'data_audit/source_check.json、data/raw')
feat=js(O+'features/summary.json')
cols=js(O+'features/mean/manifest.json')['tree_columns']
table(B+'/tree_features.csv','position feature',enumerate(cols),O+'features/mean/manifest.json')
meas=feat['measurement_channels'];cal=feat['calendar']
table(B+'/sequence_features.csv','network input position feature',([net,stream,i,name] for net,stream,names in [('LSTM','x',meas+cal+[n+'_missing' for n in meas]),('Informer','测量',meas),('Informer','时间',cal)] for i,name in enumerate(names)),O+'features/summary.json、src/data/features.py、README.md、docs/stage5_informer.md')
mapping=N+'feature_importance/feature_group_mapping.csv'
groups={(r['target_pollutant'],r['feature_name']):r['feature_group'] for r in rows(mapping)}
a3=L+'preflight/a3_feature_mapping.csv'
rf=[[r['target'],r['position'],r['a3'],r['e5'],groups.get((r['target'],r['a3']),U),r['source']] for r in rows(a3) if r['version']=='mean']
print('feature mapping',len(rf),sum(U in r for r in rf),flush=True)
table(B+'/residual_features.csv','target position A3 E5 feature_group E5_source',rf,a3+' + '+mapping+'，按目标取 mean 列序；全版本见 E5 preflight')
put(B+'/data_processing.md','''# 数据来源、口径与检索位置

- 巴黎论文 Forecasting urban air quality in Paris using ensemble machine learning: A scalable framework for environmental management，DOI 10.1371/journal.pone.0336897。参考模型论文 A Hybrid Informer-LightGBM Framework for Enhanced Carbon Emission Forecasting in Industrial Parks，DOI 10.1109/PRAI67447.2025.11412884。出处为 references 文件名及 09 中开发任务书的 DOI。无外部补查。
- 发布记录及下载页 https://zenodo.org/records/17167030 （v1），逐件原名、字节、发布 MD5 与本次 SHA256 见 raw_files.csv。两 CSV 相同；实际使用 Raw_DATA.csv。字段、单位与缩放除数见 data_audit/column_description.csv。发布者更早的处理与逐点插补标记 unavailable，掩码只能代表发布时可见值。CO 单位未决，第 6 列原码留档，排除建模。具体证据见 06 的项目 README 第 29–40 行。
- 已执行处理见 scripts/quality_audit.py 与 data_audit。2023-01-01 00 至 12-31 23，8636×12，首行保留。第 2 列按 %Y-%m-%dT%H:%M:%S 解析，第 1 列按 %m/%d/%Y %H:%M 辅查。整行和标签 duplicated 均 0，重复时刻会中止。按无偏移标签排序并每小时 reindex，79 段缺口补 124 行至 8760，DST 两处保留，不转换为 UTC。
- 无法解析和哨兵值转空。风向 999，风速、温度 9999，能见度 999999，海平面气压 99999，污染物 −999。气压质量码 2 的 4 条标记保留，保留高浓度。清洗后逐格 notna，按目标原始观测选标签。missing_statistics.csv 区分原行与小时轴，abnormal_records 和 missing_intervals 提供明细。PM2.5 有效 8569 个，扣除开头 24 小时后 8545 个。按目标时刻 5606/1402/1752 小时，日期见 split_indices.json，五目标有效数见 stage8_5_e4/final/pollutant_sample_counts.csv。
- 正式 Mean 为训练列均值。FoldImputer 的 MICE 用 BayesianRidge、均值初始化、max_iter=10、sample_posterior=True，42–46 各一版。每行十测量及小时与星期周期项，正滞后 1/3/6/12/24 小时，缺历史用训练均值。固定条件回归，按种子、步骤与绝对小时取样，保留观测，常量列用常量，全空列保持缺失。仅填补值施加物理边界。E1 先遮蔽后造 lag，详 04。真实标签不插补。
- 最终插补与输入 MinMaxScaler 限首 5606 小时，目标另按训练有效观测拟合（PM2.5 为 5491）。树用原尺度。窗口 [s−24,s−1]，允许跨划分引用既往值，插补辅助项最早可达 s−48。三折另按历史拟合，内部早停段不进神经网络预处理拟合。测试不选参。原方案与论文参数差异见 README 第 96 行，smoke 非正式。
- tree_features.csv 是独立树 306 列有序模板，包含滞后、历史缺失、滚动与日历。sequence_features.csv 给出网络通道，缺失标记为逻辑名称，月除以 12。residual_features.csv 每目标 202 列，零基序号。全六版另见 04 的 a3_feature_mapping.csv。
- data_storage_summary.csv 为原工程资产定位表，省略 smoke、镜像与部分任务回执。key_candidate 从字段与用途推定，未逐表验证唯一性，分区路径也可能参与标识。main_fields 截前 24 项。CSV 除两原件均去表头，Parquet 含物理索引列，NPZ 展示各数组形状，JSON 记录顶层长度或键数，日志统计行。权重、非矩形文件及无明确键使用 unavailable，不反序列化模型。上游下游按模块归类，单文件血缘以原 manifest 为准。
''','README.md、configs/core.yaml、scripts/quality_audit.py、src/data/*、outputs/data_audit/*、outputs/features/*、outputs/imputation/run_config.json、开发任务书')
# formal method evidence
cp(L+'integrated/all_experiment_matrix_v2.csv',C+'/experiment_matrix.csv')
for f in files:
 if f.startswith(O+'core_formal/preparation/') or f in [O+'core_formal/results/fold_boundaries.csv',Q+'core/task_list.csv',Q+'core/results/oof_fold_boundaries.csv',Q+'core/results/feature_dictionary.csv',L+'preflight/fold_inventory.csv',T+'audit/stacking_oof_validation.csv'] or (f.endswith('/oof/fold_boundaries.csv') and f.startswith('partner_delivery/') and 'smoke' not in f and 'baseline_preflight' not in f) or (f.startswith(O+'informer/full/') and f.endswith('hyperparameters.json')):
  cp(f,C+'/records/'+f)
bounds=rows(L+'preflight/fold_inventory.csv')[:3]
put(C+'/model_configuration.md','''# 正式预测方法与复用关系

experiment_matrix.csv 直接取 integrated/all_experiment_matrix_v2.csv，100 行，五目标 × 十方法 × Mean/MICE 集成，单成员另见 all_pollutants_single_v2.csv。预测配置、验证和测试指标行、折任务、实际独立训练次数分别计数。五目标均单独预测下一小时有效观测，CO 维持来源尺度。单版为 mean、mice_01 至 mice_05。每套模型输出原尺度预测，最终浓度 max(0, raw)，五成员按目标时刻对齐后平均各自最终值再评分。原始预测另行平均。MICE 是五条预测的集成。模型种子 42，MICE 42–46，CPU 4 线程，workers 0。下表源码相对 07_code。

|预测方法|实际输入与拟合、输出|实现定位|
|---|---|---|
|Persistence|本版 s−1 目标值直接输出；无训练、损失和模型随机性|partner_delivery/reproduce/train.py，PM2.5 见伙伴 e2_baselines/reproduce/train.py|
|Seasonal Persistence|本版 s−168 同小时目标值；无训练、损失和模型随机性|同上，按小时索引|
|Random Forest|原尺度 306 列，800 树，min_samples_leaf 8，其余沿 sklearn 默认，平方误差分裂，树均值|src/models/baselines.py tree_model，伙伴 train.py|
|Gradient Boosting|同 306 列，600 树，学习率 0.1，深 3，叶最小 8，默认平方误差，逐树加法|同上|
|LightGBM|同 306 列，regression/L2，300 树，学习率 0.05，叶 15，深 5，min_child_samples 20。固定树数，记录 L2|同上|
|Stacking|RF、GBM 同折原尺度未截断预测两列，元模型同独立 LightGBM 参数和损失，输出浓度|伙伴 train.py 的 run_folds 与 run_final，src/models/baselines.py|
|LSTM|24×26，十测量、六日历、十缺失标记，单层 hidden 64，末步 Dropout 0.2 → Linear(64,1)|src/models/baselines.py，伙伴 train.py|
|Informer|encoder 24×10，decoder 12 步历史接 1 步全零，六时间项独立 timeF，输出一维。ProbSparse、蒸馏，d_model 32，4 头，编码 2 层，解码 1 层，FFN 64，factor 5，GELU，dropout 0.1|src/models/informer.py 和 informer2020，scripts/core_formal_models.py、e4_models.py|
|Informer-LightGBM|基础 Informer + A3 的 202 列残差树，原尺度相加再截断|src/training/hybrid.py、scripts/core_formal_models.py、e4_models.py|
|LSTM-LightGBM|复用正式 LSTM 原始预测，替换 A3 的基础预测并重算 predicted_change，其余列对齐历史矩阵|scripts/16_e5_lstm_lightgbm.py、e5_publish_target.py|

神经网络统一训练策略为独立目标 MinMax 缩放，MSE、Adam 0.001、batch 32，最多 30 轮，patience 5，保留最低验证损失权重，逆变换至原尺度。早期阶段 5 的 5 轮上限只用于 smoke。正式超参见 records/outputs/informer/full 与 docs/stage9_5_e5_lstm_lightgbm_report.md。树模型直接用训练标签，未按论文额外搜索。

## 三折顺序
Stacking 初始历史取训练段前半，后半连续三块。每次从年初到预测前一小时拟合插补、特征和 RF、GBM，合并 OOF 有效标签训练元树，验证与测试用全训练期基础预测。见 records/partner_delivery 下各 fold_boundaries.csv。神经残差折把各段历史再分前 80% 拟合、末 20% 内部早停，直接用最佳权重预测折外。下表来自 E5 preflight/fold_inventory.csv 的 PM2.5 Mean，含端点。各目标六版实录在 records 下。

|折|拟合|内部早停|OOF|
|---|---|---|---|
'''+''.join('|'+r['fold']+'|'+'|'.join(r[k+'_start']+' 至 '+r[k+'_end'] for k in ['fit','internal_val','prediction'])+'|\n' for r in bounds)+'''
残差标签 y_true − y_pred_base_raw，predicted_change = y_pred_base_raw − target_lag1。两种残差树均用 regression_l1（绝对误差），300 树，学习率 0.03，15 叶，深 4，min_child_samples 20，reg_alpha 0.1，reg_lambda 1.0，random_state 42，n_jobs 4。推理为 max(0, base_raw + predicted_residual)。

E1 评插补恢复；E2 是 PM2.5 九模型。E3 仅 MICE，A1 独立 Informer，A2 单列未截断基础预测拟合残差，A3 完整 202 列。A1/A3 复用 E2，A2/A3 共用 OOF。E4 新增四目标并并入 PM2.5。Stage9 在九模型上分析。E5 为事后替换，复用 30 组 LSTM 预测，增加 90 个折外 LSTM 和 30 个残差树训练任务，最终十模型。详 04 各阶段报告与 05 审计。
''','src/models/、src/training/hybrid.py、partner_delivery/reproduce/train.py、docs/stage7_core.md、docs/stage9_5_e5_lstm_lightgbm_report.md、'+L+'preflight/fold_inventory.csv')


# Result partitions
def result(f,d):cp(f,D+'/'+d)
for f in files:
 p=P(f);name=p.name
 if p.suffix not in ['.csv','.md','.png','.json']:continue
 if f.startswith(S) and name.startswith(('e1_','e2_','e3_','comparison_changes','mice_metric','model_timing','experiment_configs')):
  result(f,'E1_E2_E3/'+name)
 elif f.startswith(T) and p.parent==P(T) and p.suffix in ['.md','.csv'] and p.stem not in ['manifest','chart_catalog','evaluation_timestamps']:
  result(f,'E4_9models/'+name)
 elif f.startswith(N) and p.suffix in ['.csv','.md'] and name not in ['manifest.csv','chart_catalog.csv','execution_status.csv','tree_training_curves.csv','feature_importance_normalized.csv']:
  result(f,'Stage9_9models/'+f[len(N):])
 elif f.startswith(L) and p.suffix in ['.csv','.md'] and not any(k in f for k in ['/tasks/','/smoke/','/preflight/']) and name!='chart_catalog.csv':
  result(f,'E5/'+f[len(L):])
 elif f.startswith('docs/stage9'):
  result(f,'reports/'+name)
 elif f in ['docs/stage8_final_validation.md','docs/stage8_5_final_validation.md']:
  cp(f,E+'/'+f)
 elif f.startswith('outputs/最终汇报素材/01_可插图件/') and p.suffix=='.png' or f=='outputs/最终汇报素材/主图索引.csv':
  result(f,'figures_9models/'+f.split('/',2)[2])
for sub in ['residual_analysis/residual_prediction_metrics','residual_analysis/residual_error_contribution','statistical_tests/bootstrap_results','statistical_tests/bootstrap_block_sensitivity']:
 extract(L+'analysis/'+sub+'.csv',D+'/NO2/'+P(sub).name+'.csv',lambda r:r['target_pollutant']=='NO2' and (r.get('model_name')=='LSTM-LightGBM' or 'LSTM-LightGBM' in (r.get('candidate'),r.get('reference'))))
put(D+'/NO2/readme.md','''# NO₂ 残差修正失效的现有证据

仅筛选 E5/analysis 原行，保留两种方案、原有成员与分层，不能累加 overall 和子组。下表定位 test、LSTM-LightGBM 对 LSTM，n=1740。数值按原记录舍入。

|imputation_id|残差预测 R²|ΔSE 总和|ΔMSE|ΔRMSE 与 95% 区间|
|---|---:|---:|---:|---|
|mean|−0.8422|−17590.58|−10.1095|+0.8671 [0.7250, 1.0190]|
|ensemble|−0.6942|−12252.47|−7.0417|+0.6222 [0.5042, 0.7513]|

residual_prediction_metrics 取 r2（残差尺度）。residual_error_contribution 取 dimension=overall，基础减融合，负值表示平方误差增加。bootstrap_results 取 comparison_group=A、metric=delta_rmse，候选减基线，正值表示 RMSE 增大。区间来自配对 24 小时移动块、5000 次、逐比较百分位，其他块长看 sensitivity 原行。网络组件的因果解释 unavailable。其他对照和成员不能混入本表。
''',L+'analysis/{residual_analysis,statistical_tests}，docs/stage9_5_e5_lstm_lightgbm_report.md')
put(D+'/reading_notes.md','''# 汇总口径
1. 首选 E5/integrated/all_pollutants_summary_v2.csv（200 行），对应十模型 × 五目标 × Mean/MICE 集成 × 两个划分。single_v2 是 Mean 和 5 成员（600 行），Mean 重叠。排名和 Skill 用同目录 v2。E5/results 单独列出替换结果和框架比较。
2. E1_E2_E3 中 E1 仅验证集有效观测，种子 42，逐变量无放回抽取约 5%、10%，或十变量共同观测窗口内三个互不相邻 12 小时块，先遮后构造滞后，保留前 24 小时历史。恢复主值为五套逐点均值。改善见 Stage9_9models/imputation_analysis/imputation_relative_improvement.csv。E2 为 PM2.5，E3 看 e3_ablation 与 comparison_changes 的基准、符号和 pct_change。
3. E4_9models 中 common_timestamp_* 的验证/测试交集为 877/1686 小时，仅九模型，常规评价按各目标有效时刻。Stage9_9models 保留历史机制、SHAP、敏感性、综合分析及 conclusion_matrix。reports/stage9_analysis.md 是早期单目标版，stage9_analysis_report.md 是五目标版。figures_9models 只收历史 PNG 和原索引，原 SVG/重绘表路径相对 outputs/最终汇报素材。E5 发展后的结论应使用十模型结果。
4. E5/analysis 为补充分析，部分表亦有旧框架对照。NO2 子目录是筛选副本。不要拼接历史、对照、成员、重复筛选及综合表。既有报告引用路径以原项目为根。E1–E4 正式解释见 05_validation/docs。原始逐点预测、逐树训练曲线和逐特征归一化大表留在原路径（02 索引）；保留组别、成员稳定性与 SHAP 汇总。
''',S+'、'+T+'、'+N+'、'+L+'、README.md')
hints={'data_analysis':'分布与时序相关','imputation_analysis':'缺失结构与恢复收益','ensemble_analysis':'成员差异与集成分解','training_analysis':'收敛、复杂度与跨端计时','residual_analysis':'残差预测与误差机制','stacking_analysis':'Stacking 互补与分布偏移','peak_analysis':'高值、快变与事件','statistical_tests':'配对块重采样与块长敏感性','feature_importance':'特征贡献与分组','cross_pollutant_analysis':'跨目标适用性','summary':'结论矩阵与局限','integrated':'十模型主表与排名','results':'基础模型替换与对照'}
figs={P(r['png']).name:r for r in rows('outputs/最终汇报素材/主图索引.csv')}
ri=[]
for y,x in list(sources.items()):
 if not y.startswith(D+'/') and y not in [E+'/docs/stage8_final_validation.md',E+'/docs/stage8_5_final_validation.md']:continue
 p=P(y)
 sect=p.parts[1]
 area=next((v for k,v in hints.items() if k in p.parts),'对照与复核')
 scope='按来源报告分层，不累加'
 stage=sect
 if sect in ['E1_E2_E3','docs']:
  stage='E4' if '8_5' in y else {'e1':'E1','e2':'E2','e3':'E3'}.get(p.stem[:2],'E1–E3')
  scope='人工遮蔽·验证有效点' if stage=='E1' else '五目标历史九模型' if stage=='E4' else 'PM2.5，按成员与划分区分'
 elif '9models' in y:scope='历史九模型，按表中目标与划分；共同时间仅限敏感性'
 elif sect in ['E5','NO2']:scope='筛选副本，不重复统计' if sect=='NO2' else '十模型主比较' if 'integrated' in y else 'E5 补充及既有对照'
 elif sect=='reports':stage='E5' if '9_5' in y else 'Stage9'
 desc=p.stem
 if p.suffix=='.csv':
  with open(R/y,encoding='utf-8-sig') as h:desc+=' · '+', '.join(next(csv.reader(h))[:15])
  if 'single' in y:scope+='，Mean 与单成员'
 if p.name in figs:desc=figs[p.name]['标题'];scope=figs[p.name]['筛选与处理'];area=figs[p.name]['图注']
 ri.append([y,desc,x,stage,scope,area])
table(D+'/result_index.csv','file_path content source_file experiment statistical_scope recommended_use',ri,'04_results 及 05 的 E1–E4 验收报告')
print('results',len(ri),flush=True)
# validation
for f in files:
 p=P(f)
 if (f.startswith('docs/stage8') or f.startswith('docs/stage5') or f.startswith('docs/stage6') or
 f.startswith(T+'audit/') or f.startswith(Q+'core/preparation/') or
 f.startswith(L+'preflight/') or f.startswith(N+'receipts/') or
 f.startswith('partner_delivery/audit/') or
 f.startswith('partner_delivery/') and (p.name in ['REPORT.md','failures.csv','verification.json','audit_run.json','lstm_replay.json','source_checks.json','lightweight_status.csv'] or 'baseline_preflight/' in f and 'audit' in p.name) or
 f.startswith(O+'informer/full/') and p.name=='preflight.json' or
 f in [O+'visualization_data/audit_report.md',O+'core_formal/partner_verification.json',O+'core_formal/progress.csv',O+'core_formal/delivery.json',O+'core_formal/preparation/freeze.json',Q+'core/freeze.json',Q+'core/progress.csv',Q+'core/results/replay.csv',O+'stage9_analysis/audit.json',N+'execution_status.csv',N+'frozen_inputs.json',N+'statistical_tests/bootstrap_validation.json',N+'feature_importance/shap_validation.json',O+'dashboard_data/dashboard_data_audit.json',L+'freeze.json',L+'analysis/analysis_receipt.json'] or
 any(f.startswith(a) and p.name in ['audit.json','metric_reconciliation.csv','cross_end_validation.csv','handoff.json','delivery.json'] and 'smoke' not in f for a in [O+'stage8_core/',S,Q+'core/',T,N,L])):
  if P(f).suffix in ['.csv','.md','.json','.log']:cp(f,E+'/'+f)
checks=[]
def check(obj,method,expect,actual,status,src,issue='无记录',fix='不适用',kind='历史'):
 checks.append([f'V{len(checks)+1:03}',obj,method,expect,actual,status,src,issue,fix,kind])
def ok(obj,meth,exp,act,src):check(obj,meth,exp,act,'通过',src)
check('来源获取','网络下载及本地预检','四文件齐备','初始 DNS 退出 6，缺件','失败后恢复','README.md','初次下载失败','后续本地四件 MD5 通过')
ok('发布文件与时间轴','逐件 MD5，整行及时间标签重复计数','摘要匹配、重复为零','4 文件，0 重复，124 小时缺口补网格',O+'data_audit/data_summary.json、source_check.json')
check('源字段','对照论文表与数据字典','含义与单位明确','第6列、CO、时区仍有歧义','保留限制','README.md#L31-L40','论文缺失计数与发布件不同','排除第6列、保留源尺度和标签')
ok('阶段一至四留存','既有文件指纹前后复核','文件不变','172 项一致',O+'visualization_data/audit_report.md')
ok('Informer 防泄漏','扰动目标与未来观测','当前预测不变','历史 smoke 回放通过','docs/stage5_informer.md')
ok('折外隔离','检查拟合、早停与预测顺序','无越界','阶段六验证及后续正式 OOF 核验','docs/stage6_hybrid.md、'+T+'audit/residual_oof_validation.csv')
ok('PM2.5 正式核心','任务回执、独立模型与集成对齐','35 任务、六版本','passed',O+'stage8_core/audit.json')
ok('E1–E3','逐项指标复算','绝对差 ≤1e-10','2460 项，最大 4.55e−13',S+'audit.json')
check('跨端摘要','SHA256','全部一致','1610 pass，1 documentation_difference','文档差异',S+'cross_end_validation.csv','README 变化','保留差异，不影响数值验收')
ok('E4 本端','任务、回放和指标核查','四目标六版','120 项任务，736 项指标比较',Q+'core/audit.json')
check('E4 总体验收','冻结清单、复算与测试','来源一致，无拟合','5617 次比对，4 条 README 差异','有条件通过',T+'audit.json','同一 README；旧套件有临时拟合','保留偏差；正式文件未改变，后续仅无拟合回归')
doc='docs/stage8_5_final_validation.md#L353'
check('历史 Informer smoke','默认 torch 回放','28/28','1 项失败，21/234 超容差，最大 2.861023e−06','失败',doc,'运行环境差异','按冻结路径重试')
ok('历史回放复核','PyTorch 2.5.1+cpu','28/28','28/28',doc)
check('历史全套测试','核对无拟合约束','无拟合','两次旧套件均临时拟合插补器与 Stacking 元模型','执行偏差',doc,'临时副本，未写回正式结果','改用无拟合回归；本次未跑测试')
check('共同时间测试','首版发布测试','0 error','FAILED (errors=1)','失败',T+'audit/publication_tests.log','查询变量作用域','修复后进入 29 项验收')
ok('E4 发布回归','只读验收','无失败或跳过','29 项全通过',T+'audit/acceptance_tests.json')
for t,label in [('prediction_integrity_checks','预测完整性'),('prediction_count_validation','预测计数'),('ensemble_reconciliation','成员对齐均值'),('stacking_oof_validation','Stacking 折边界'),('residual_oof_validation','残差折边界'),('metric_reconciliation','指标复算')]:
 f=T+'audit/'+t+'.csv'
 check('E4 '+label,'按行核对 '+t,'符合冻结口径',str(len(rows(f)))+' 条核查记录，详原表','随总验收有条件通过',f,'沿用 E4 总限制','参见正式报告')
for f in files:
 if not f.startswith('partner_delivery/'):continue
 if f.endswith('/failures.csv'):
  for r in rows(f):
   check(r['stage']+' '+r.get('item',''),'伙伴原失败登记','正常完成',r.get('reason',r.get('detail')),r['status'],f,('无记录' if r['status']=='passed' else '待确认' if 'pending' in r['status'] else '历史失败或版本差异'),r['resolution'])
 if f.endswith('/verification.json'):
  a=js(f)
  check('/'.join(f.split('/')[1:-2]),'伙伴回放与核验','passed',a.get('status',U),a.get('status',U),f)
ok('Stage9','模块与冻结文件复核','零失败及无改写','493 通过，4346 项不变',N+'audit.json')
ok('Stage9 SHAP','贡献校验','通过','passed，CPU pred_contrib',N+'feature_importance/shap_validation.json')
ok('Stage9 Bootstrap','块长与重复次数','24h 主分析，12/48/72h 敏感性','83 主比较、30 敏感性比较，5000 次',N+'statistical_tests/bootstrap_validation.json')
ok('E5 预检','复用计划与折矩阵','30 版本、90 折','passed',L+'preflight/preflight_audit.json')
ok('E5 发布','历史 SHA256、矩阵、集成与块检验','历史不变、十模型齐全','4466 文件，90 折，200 主行，600 单版行，50 主比较、20 敏感性，5000 次',L+'audit.json')
ok('网站数据','冻结导出与读回','通过','314 文件摘要，309 schema，41 目录项','dashboard/docs/data_validation.json')
ok('网站构建','正式构建与静态 HTTP','构建可展示','D6 记录已完成','dashboard/docs/development_report.md')
ok('网站回归','Chrome 页面、交互与离线测试','通过',str(len(js('dashboard/docs/browser_validation.json')['checks']))+' 条检查，passed=true','dashboard/docs/browser_validation.json')


# Reproducibility and source code
for f in files:
 p=P(f)
 if f in ['README.md','docs/stage7_core.md',S+'environment_summary.json',N+'analysis_config.json',O+'core_formal/preparation/environment.json'] or (f.startswith('partner_delivery/') and p.name=='REPRODUCE.md'):
  cp(f,F+'/'+f)
def command(*cmd):
 try:return subprocess.check_output(cmd,stderr=subprocess.DEVNULL,timeout=10).decode('utf8','replace').strip()
 except Exception:return U
mem=(ctypes.c_uint64*8)()
mem[0]=64
ram=round(mem[1]/2**30,2) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) else U
def current(pkg):
 try:return next(d.version for d in importlib.metadata.distributions(path=[p for p in sys.path if '.stage2-deps' not in p]) if (d.metadata['Name'] or '').lower()==pkg.lower())
 except (StopIteration,importlib.metadata.PackageNotFoundError):return U
env=js(S+'environment_summary.json')
deps=js(O+'imputation/run_config.json')['versions']
torch=js(next(P('outputs/informer/full/mean').glob('*/hyperparameters.json')))['torch']
table(F+'/versions.csv','component local_formal partner_formal current_python_default',
 [[k,{'torch':torch,'lightgbm':'4.6.0','python':'3.12.0'}.get(k,deps.get(k,U)),v,platform.python_version() if k=='python' else current(k)] for k,v in env['partner']['environment'].items()],
 'README.md、outputs/informer/full/mean/*/hyperparameters.json、outputs/imputation/run_config.json、'+S+'environment_summary.json、本次 importlib.metadata')
pkg=js('dashboard/package.json')
lock=js('dashboard/package-lock.json')['packages']
table(F+'/web_versions.csv','package declared locked installed_now',((k,v,lock.get('node_modules/'+k,{}).get('version',U),js('dashboard/node_modules/'+k+'/package.json')['version'] if P('dashboard/node_modules/'+k+'/package.json').exists() else U) for k,v in {**pkg['dependencies'],**pkg['devDependencies']}.items()),'dashboard/package*.json 及当前已安装包的 package.json')
put(F+'/reproduction.md',f'''# 复现证据与入口

历史环境见 versions.csv（本端各阶段拼列，来源为项目 README、插补配置与正式 Informer 超参；伙伴取 stage8_final/environment_summary.json）。本端 {env["local"]["platform"]}，{env["local"]["cpu"]}。伙伴 {env["partner"]["hardware"]["os"]}，{env["partner"]["hardware"]["processor"]}，16 逻辑核。历史内存 unavailable，跨机器运行时间及含预处理、共享模型的计时不可直接排名。两端正式协议 CPU 上限 4 线程，DataLoader workers 0，模型与遮蔽种子 42，MICE 42–46，Bootstrap 42。伙伴早期 smoke 的替代环境及失败见 05；默认 torch 与冻结版本要分开。Python 全量锁 unavailable；保留真实版本记录。前端历史 Windows、Node 24、npm 11、Chrome，锁和声明在 07_code/dashboard。历史补丁号 unavailable。

本次只读采集为 {platform.platform()}，{platform.processor()}，{os.cpu_count()} 逻辑 CPU，物理内存约 {ram} GiB，Python {platform.python_version()}，Node {command('node','--version')}。当前解释器默认分发包、安装状态见两张版本表。归档另读取项目本地 .stage2-deps/cp312 下 PyArrow 的文件元数据接口。未加载实验模块、权重或测试。

## 原项目命令索引
仅供在独立复现实验目录核对。需要原数据、已有检查点与实际路径，部分命令将训练或写盘。本材料包不包含完整运行环境。阶段一至四的命令及本机 torch 环境变量见本目录 README.md。阶段七的准备、恢复、发布详 docs/stage7_core.md。伙伴端基线在 partner_delivery 内按各 REPRODUCE.md 与 reproduce/train.py 运行，历史用户路径已脱敏。

~~~text
python scripts/01_inspect_data.py --config configs/core.yaml
python scripts/02_preprocess_data.py --config configs/core.yaml
python scripts/03_evaluate_imputation.py --config configs/core.yaml
python scripts/04_build_features.py --config configs/core.yaml
python -B scripts/08_core_formal.py run --resume
python -B scripts/08_core_formal.py publish
python -B scripts/08_core_formal.py validate
python -B scripts/10_validate_core.py
python -B scripts/11_validate_final.py
python -B -u scripts/13_stage8_5_e4.py run
python -B scripts/13_stage8_5_e4.py validate
python -B scripts/14_validate_e4_final.py all
python -B scripts/15_stage9_analysis.py all --resume
python -B scripts/15_stage9_analysis.py validate
python -B scripts/16_e5_lstm_lightgbm.py run --target <目标> --resume
python -B scripts/e5_publish_target.py --target <目标>
python -B scripts/e5_final_analysis.py
python -B scripts/e5_final_delivery.py
python -B scripts/e5_final_delivery.py --validate
~~~

网站在 dashboard 目录使用 python scripts/prepare_data.py、python scripts/validate_data.py，npm run typecheck、npm run build。已有 dist 时 python -m http.server 4173 --bind 127.0.0.1 --directory dist，访问 http://127.0.0.1:4173/ 。node tests/browser.mjs 会刷新实测文件，本次未执行。完整说明在 08_dashboard。早期 PM2.5 单目标 Stage9 的原入口未保留。
''','README.md、docs/、partner_delivery/**/REPRODUCE.md、dashboard/README.md、正式环境记录及本次系统查询')
guide={'scripts/quality_audit.py':['save_hourly_data','audit'],'src/data/imputation.py':['FoldImputer.fit','FoldImputer.transform'],'src/data/features.py':['tree_features','fit_scalers'],'src/models/baselines.py':['tree_model','LSTMRegressor','train_lstm'],'src/models/informer.py':['InformerConfig','Informer'],'partner_delivery/reproduce/train.py':['run_folds','run_final'],'src/training/hybrid.py':['residual_features','regressor_params'],'scripts/core_formal_models.py':['fold','residual'],'scripts/core_formal_results.py':['ensemble'],'scripts/11_validate_final.py':['score'],'scripts/16_e5_lstm_lightgbm.py':['train_fold','train_residual'],'scripts/s9_bootstrap.py':['draw_starts','block_sums'],'scripts/e4_final_validation.py':['folds'],'dashboard/src/pages/Performance.tsx':['Performance']}
ci=[];gi=[]
def role(f):
 if f.startswith('dashboard/'):return '网站','图表交互、数据管道与构建'
 if f.startswith('partner_delivery/'):return 'E2/E4','伙伴端基线、OOF 与交付验证'
 for label,exp,fn in [('e5','E5','LSTM 残差训练与发布'),('e4','E4','多污染物扩展与核验'),('s9_','Stage9','冻结结果分析与统计'),('stage9','Stage9','模块调度'),('informer','E2–E4','Informer 网络与推理'),('hybrid','E2–E5','折外残差与 A3'),('baseline','E2/E4/E5','树与 LSTM 基线'),('core_formal','E2/E3','正式训练、消融和集成'),('feature','E2–E5','历史特征与缩放'),('imput','E1–E5','插补与恢复'),('stage2','E1–E5','插补与遮蔽'),('preprocess','E1–E5','插补入口'),('audit','E1–E5','数据质量审计'),('inspect','E1–E5','数据来源核验'),('valid','E1–E4','结果复算验收'),('test','阶段测试','历史测试用例'),('retention','E1–E4','可视化数据留存')]:
  if label in f.lower():return exp,fn
 return '公共/历史','配置、交付或辅助工具'
for f in files:
 p=P(f)
 if not f.startswith(('src/','scripts/','configs/','tests/','dashboard/','partner_delivery/')) or 'smoke' in f:continue
 if p.suffix not in '.py .ps1 .ts .tsx .css .mjs .bat .html .yaml'.split() and p.name not in ['package.json','package-lock.json','tsconfig.json']:continue
 if f.startswith(('dashboard/public/','dashboard/docs/')):continue
 y=G+'/'+f
 cp(f,y)
 exp,why=role(f);sym=[]
 if p.suffix=='.py':
  for node in ast.parse(rd(f)).body:
   if isinstance(node,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
    sym.append((node.name,node.lineno,node.end_lineno))
    if isinstance(node,ast.ClassDef):
     sym.extend((node.name+'.'+z.name,z.lineno,z.end_lineno) for z in node.body if isinstance(z,ast.FunctionDef))
 elif p.suffix in ['.tsx','.ts','.mjs']:
  s=rd(f).splitlines()
  heads=[(m[1],i) for i,l in enumerate(s,1) if (m:=re.search(r'^(?:export (?:default )?)?(?:async )?function (\w+)',l))]
  sym=[(n,i,next((j for j in range(i+1,len(s)+1) if s[j-1]=='}'),len(s))) for n,i in heads]
 picks=[]
 for n,i,j in sym:
  if n in guide.get(f,[]):
   gi.append(f'|{exp}|{f}|{n}|{i}–{j}|{why}|')
   picks.append(n)
 ci.append([y,f,', '.join(f'{n} L{i}-{j}' for n,i,j in sym) or '文件级',why+' / '+p.stem,exp,'Word 候选 '+', '.join(picks) if picks else '电子附录'])
table(G+'/code_index.csv','file_path original_path function_or_class purpose related_experiment recommended_appendix',ci,'07_code 源文件，Python AST 与前端函数定位')
put(G+'/core_code_guide.md','''# Word 代码摘录定位
行号从 1 起，含末行，路径相对本目录。优先选 save_hourly_data、FoldImputer.fit、Informer、residual_features、ensemble 和 draw_starts 的关键语句。长函数按需要节选并注明省略。run_final 内的 Stacking 分支配合 run_folds，residual 内按 A2/A3 选择列。表中其余函数供替换，完整文件进电子附录。测试与训练代码仅供查阅。

|范围|路径|函数或类|行号|用途|
|---|---|---|---|---|
'''+'\n'.join(gi)+'\n','code_index.csv 与源码')
print('code',len(ci),len(gi),flush=True)
# Dashboard
for f in files:
 if f=='dashboard/README.md' or f.startswith('dashboard/docs/') or f in [O+'dashboard_data/'+q for q in ['README.md','chart_catalog.csv','manifest.csv','data_completeness.csv','field_schema.json']]:
  cp(f,H+'/'+f.removeprefix('dashboard/'))
chart=[]
kinds='分面折线 热力矩阵 自定义时间色块 柱状图 散点图 热力矩阵 分组柱状图 多折线 排序条形图 热力矩阵 散点图 箱线图 柱状图 分组柱状图 散点图 柱状图 配对点线图 时间折线 分组柱状图 森林图'.split()
for num,name,body in re.findall(r'^## (C\d+) · ([^\n]+)\n(.*?)(?=^## |\Z)',rd('dashboard/docs/data_mapping.md'),re.S|re.M):
 x=dict(re.findall(r'^\|([^|]+)\|(.+)\|$',body,re.M))
 chart.append([num,name,x['页面'],kinds[int(num[1:])-1],x['冻结来源'],x['前端文件'],x['筛选'],x['聚合']])
table(H+'/charts.csv','chart_id name page chart_type source frontend_file filter aggregation',chart,'dashboard/docs/data_mapping.md、dashboard/src/pages/*.tsx')
put(H+'/dashboard_guide.md','''# 网站展示证据
React 18.3.1、TypeScript 5.8.3、Vite 6.4.1、ECharts 5.6.0 Canvas。hash 路由按页读取本地 JSON，内存复用已加载请求。冻结数据的来源清单在 outputs/dashboard_data，准备与校验脚本、锁文件和浏览器测试在 07_code/dashboard。构建后 dist 经本地 HTTP 离线提供，无需远程数据接口。README 是站点原说明。

|已有截图，位于 docs/screenshots|页面与演示范围|
|---|---|
|01-overview|研究总览 C01–02，年度序列和 Skill，点选格子切换预测目标|
|02-imputation|数据与插补 C03–07，悬浮读取缺失时刻，比较遮蔽与五成员收益|
|03-performance、06-performance-1366|预测性能 C08–12，切换污染物、Mean/MICE 和划分，多模型曲线叠加，图例显隐、滚轮或滑块缩放与十字悬浮，排名仍按全段|
|04-residual|异构残差学习 C13–17，查看消融、基础网络切换、NO₂ 负收益及修正演示|
|05-insights|深度发现与结论 C18–20，固定峰值、快速变化和区间估计|

charts.csv 对照原 data_mapping.md，实际筛选和聚合以原文为准。docs/development_report.md D6、data_validation.json 和 browser_validation.json 为历史构建和功能证据。6 张为既有实测 PNG；未刷新截图。若需要交互特写，单独截 C08 多曲线缩放悬浮、C14 选择 NO₂/LSTM、C20 区间提示。截图不等同于 AI 对话记录。
''','dashboard/docs/、dashboard/README.md、dashboard/package.json')
# AI and contribution
prompts=sorted(f for f in files if '/' not in f and 'Codex' in f)
for p in prompts:cp(p,I+'/'+p)
git=command('git','log','--date=short','--format=%h|%ad|%s')
table(I+'/git_history.csv','commit date subject',(s.split('|',2) for s in git.splitlines()),'git log，去除身份字段')
ai=[]
for p in prompts:
 for i,l in enumerate(rd(p).splitlines(),1):
  if l.startswith('## '):
   ai.append([l[3:],'Codex（任务书指定）','提示词/约束，实际执行归属 '+U,p+'#L'+str(i),'见 01_project 与 07_code 对应模块，逐轮输出 '+U,U,I+'/'+p])
for stage,task,artifact,proof,human in [
 ('E1–E3','历史环境、轻量回放与基线复现',M+'e2_baselines/reproduce/train.py',M+'baseline_preflight/logs/failures.csv','预检曾待确认，正式结果另见 stage8_final'),
 ('E4','四目标伙伴复现工作目录及补验','partner_delivery/reproduce/train.py','partner_delivery/total/REPRODUCE.md','CO 经人工确认补验，见 partner_delivery/CO/logs/failures.csv'),
 ('Stage9','五目标机制分析','scripts/15_stage9_analysis.py','docs/stage9_analysis_report.md',U),
 ('E5','替换与交付','scripts/16_e5_lstm_lightgbm.py','docs/stage9_5_e5_lstm_lightgbm_report.md',U),
 ('网站','页面、交互和浏览器测试','dashboard/src、dashboard/tests/browser.mjs','dashboard/docs/development_report.md',U)]:
 ai.append([stage,'Codex 环境有记载，逐项生成归属 '+U if stage.startswith('E') and stage!='E5' else U,task,U,artifact,human,proof])
ai.append(['本次归档','Codex + Python','只读提取与归档','本轮用户任务说明','report_materials/01_project/archive_builder.py',U,'report_material_manifest.csv'])
table(I+'/ai_usage_evidence.csv','stage tool task prompt_source output_artifact human_verification evidence_path',ai,'任务书、伙伴端报告、docs、dashboard/docs、本轮指令')
put(I+'/contribution_evidence.md','''# 可确认的工作与归属边界

任务书原文是给 Codex 的开发要求。章节行号见 ai_usage_evidence.csv。它们可以证明拟委托范围，不能证明每一条均由 AI 完成。伙伴预检登记曾用 Codex 随附解释器，四目标复现手册提及 Codex 工作目录。除本次材料提取外，逐轮提示、答复、代码增删和个人复核对应关系 unavailable。项目范围未发现可归档的真实对话截图。未读取账号、私人会话库或 Git 作者身份。

|工作|已有材料可证明的活动|人员归属|
|---|---|---|
|研究设计|两份任务书列目标、配置与留存规范，README 载明字段决策|待用户确认|
|实验实现|07_code 下数据、模型、评估代码和 Git 早期三条提交可核对实现阶段|待用户确认|
|模型训练|core_formal 的本端任务与 partner_delivery 的基线交付可区分运行端。E5 复用和新训练见验收|待用户确认，运行端不等同个人|
|结果分析|Stage9 模块回执、统计表、E5 补充对照|待用户确认|
|网站开发|开发记录 D1–D6、截图和浏览器验证|待用户确认|
|验收|CO 原轻量折无标签，经人工确认补验，见伙伴 total/REPORT.md 和 CO/logs/failures.csv。预检“等待人工确认”仅代表当时状态。自动核验另见 05|确认人和其他手工检查待用户确认|

git_history.csv 仅列提交短哈希、日期和主题，未覆盖后期全部文件。不推断个人比例。正式提交前按人员补充具体决策、修改和复核证据，并由本人确认 AI 使用范围。
''','任务书、git log、partner_delivery、docs、dashboard/docs')


# Validate and package the collection
assert len(chart)==20 and len(cols)==306 and len(rf)==1010 and all(U not in a for a in rf)
assert len(gi)>=21 and not errors
assert len(rows(R/D/'E5/integrated/all_pollutants_summary_v2.csv'))==200
assert len(rows(R/D/'E5/integrated/all_pollutants_single_v2.csv'))==600
assert all((R/x[0]).is_file() for x in ri+ci)
assert all(P(f).stat().st_size==size and P(f).stat().st_mtime_ns==ts for f,(size,ts) in initial.items())
assert all(sha('data/raw/'+x['file'])==x['sha256'] for x in raw)
assert len(list((R/H/'docs/screenshots').glob('*.png')))==6
for t,m,e,a,f in [
 ('原件与项目清单','扫描前后大小和最后写入时间；4 个原件 SHA256 对照来源记录','不变',str(len(files))+' 项元数据一致，四原件摘要一致',A+'/file_inventory.csv'),
 ('数据资产','表头、Parquet footer 与 NPZ 头读取','可解析',str(len(storage))+' 条，解析异常 0',B+'/data_storage_summary.csv'),
 ('特征字典','列数与组名匹配','306，五组各 202','306，1010 项分组完整',B+'/residual_features.csv'),
 ('结果与附录','索引路径存在与主表规模','200 / 600 行',f'主表与单版表规模一致，结果索引 {len(ri)} 项、代码 {len(ci)} 项',D+'/result_index.csv'),
 ('站点证据','原映射和截图文件存在','20 图、6 截图','20 图、6 张 PNG',H+'/charts.csv')]:
 check(t,m,e,a,'通过',f,kind='本次归档')
check('训练与原始统计重现','只读归档','不运行','未重训、未拟合、未复跑套件','未验证','用户归档约束','历史验收不等于本次再现','保留原证据','尚未验证')
check('人工身份、AI 逐轮归属','项目范围证据','有可核实材料',U,'未验证',I+'/contribution_evidence.md','无实名分工与逐轮证据','待用户确认','尚未验证')
for r in js(N+'audit.json')['checks']:
 check('Stage9 明细',r['check'],'passed',r.get('detail') or str(r['passed']),'通过' if r['passed'] else '失败',N+'audit.json')
table(E+'/validation_summary.csv','check_id check_object check_method expected_result actual_result status source_file known_issue resolution record_type',checks,'05_validation/ 原记录、docs/、dashboard/docs/、归档元数据检查')
gaps=js('dashboard/docs/data_validation.json')['source']['historical_gaps']
put('missing_materials.md','''# 缺项与边界
以下各项均为 unavailable 或待用户确认。

|材料|原因|影响|可补充证据|
|---|---|---|---|
|历史 AI 对话、截图和逐条修改|仅有开发任务书、环境与输出记录|影响 AI 使用附录，不能用网站截图替代|从本人授权会话导出相关回合并脱敏|
|实名分工、工作量、逐项人工签字|早期 Git 记录和运行端无法确定人员|影响个人贡献章节|逐人确认设计、实现、复核与证据|
|CO 物理单位、第 6 列语义、UTC、发布前处理|字典与论文、时间标签或记录不充分|限制单位换算、时区与真实缺失解释|向发布者取得说明，现用来源尺度、无偏移标签|
|全量 Python 锁、历史 RAM、各阶段完整硬件与前端补丁版本|原记录不全|精确环境重建与耗时对比受限|取得两端原机器环境清单，当前机器仅作参照|
|旧单目标 Stage9 实现|limitations.csv 记录未留存|仅影响旧分析代码追溯|保留历史报告及五目标实现|
|历史测试首次失败的全部终端输出及独立网站构建控制台日志|现存报告、部分失败日志与验收记录不能覆盖全部终端过程|可引用已登记结果，不能声称完整回放|若留有脱敏日志可补入|
|完整参考文献著录与每项方法的独立引文|本次限已有题名、DOI 和文档来源|参考文献格式仍需核对|从原项目 references 两份论文核实作者及刊期|

## 网站校验原列缺项
原文位置 dashboard/docs/data_validation.json → source.historical_gaps。对天然缺失、过程和扩展分析仅能说明资料边界。不得以其他目标、九模型或训练量替代。如无原留存，保留 unavailable。

'''+'\n'.join('- '+x for x in gaps)+'''

## 有意未打包
权重、全量预测、重绘镜像、原数据、构建目录与大中间产物仍在项目路径。索引记录路径不保证压缩包可独立运行。历史 README 指纹差异、E4 条件通过与临时拟合偏差见 validation_summary.csv。
''','dashboard/docs/data_validation.json、Stage9 limitations.csv、docs、项目清单')
put('README.md',f'''# 巴黎多污染物预测 · 报告支撑材料

先看 **04_results/reading_notes.md** 与 **04_results/E5/integrated/all_pollutants_summary_v2.csv**，再按以下顺序定位证据。引用时带上原文件、模型版本、划分与筛选字段。

|顺序|目录|入口|
|---|---|---|
|1|01_project|project_overview.md、file_inventory.csv（{len(files)} 项）|
|2|02_data|data_processing.md、raw_files.csv、数据资产表与特征字典|
|3|03_methods|model_configuration.md、experiment_matrix.csv、records 实际折边界|
|4|04_results|result_index.csv，十模型主表、E1–E4 与 Stage9 历史证据，NO2 专项、原图|
|5|05_validation|validation_summary.csv，分历史、本次和未验证。重点查条件通过、失败及复核|
|6|06_reproducibility|reproduction.md、版本表与双端历史命令|
|7|07_code|code_index.csv、core_code_guide.md 与按原路径保存的源码|
|8|08_dashboard|dashboard_guide.md、charts.csv、原 README、docs 与截图|
|9|09_ai_contribution|ai_usage_evidence.csv、原任务书、Git 与贡献边界|
|10|根目录|missing_materials.md、report_material_manifest.csv|

**使用边界**　集成与单成员含重叠，历史九模型、筛选子表及十模型禁止相加。E4 有条件通过。项目中“原始观测”指发布时可见。任务书是要求，正式结论看原表和验收。未重跑实验或测试。

**追溯**　原路径相对项目根，归档路径相对本目录。原文引用与内部链接按项目路径保留，可查清单 original_source。清单记录实际归档字节 SHA256，因自引用不含清单自身，压缩包位于同级。复制文件尽量保留原字节，隐私替换单列标识。01_project/archive_builder.py 是本次提取脚本，和历史源码分开，已存在压缩包时禁止重复覆盖。

**清单范围**　盘点包括原工程未跟踪交付与历史镜像路径，排除隐藏环境、依赖、版本库、缓存、锁、dist、敏感命名文件与本归档。存储表缩小到主要资产，口径见 02。归档表大小和哈希只用于材料核对，未重新评分。源码/文档如含原机器用户目录，用 USER_HOME 占位。旧脚本和命令可能写盘或训练，仅读取证据无需执行。
''','归档目录、result_index.csv、validation_summary.csv')
builder=A+'/archive_builder.py'
sources[builder]='本次归档脚本（用户归档指令）'
ops[builder]='本次生成'
man='report_material_manifest.csv'
records=[]
for y,x in sorted(sources.items()):
 p=R/y
 digest=sha(p)
 if ops[y]=='复制':assert digest==sha(x),y
 if p.suffix=='.json':js(p)
 if p.suffix!='.png' and y!=builder:
  t=rd(p)
  if re.search(r'(?i)(?:[a-z]:[\\/]+users[\\/]+|/home/[^/ ]+/|sk-[A-Za-z0-9_-]{26,}|-----BEGIN (?:RSA |EC )?PRIVATE KEY|(?:api_key|password|access_token)[" ]*[:=]\s*["\x27][\w-]{8,})',t):raise ValueError('privacy review '+y)
 records.append([y,x,p.stat().st_size,digest,ops[y]])
table(man,'archive_path original_source size_bytes sha256 operation',records,'本次逐文件 SHA256')
actual={p.relative_to(R).as_posix() for p in R.rglob('*') if p.is_file()}
assert actual==set(sources),(actual-set(sources),set(sources)-actual)
with zipfile.ZipFile(Z,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for f in sorted(actual):z.write(R/f,'report_materials/'+f)
with zipfile.ZipFile(Z) as z:
 assert len(z.namelist())==len(actual)
 for f in actual:assert hashlib.sha256(z.read('report_materials/'+f)).hexdigest()==sha(R/f)
print('OK',len(actual),Z.stat().st_size,collections.Counter(ops.values()),'git',len(git.splitlines()),'RAM',ram,'checks',len(checks))
