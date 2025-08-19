import os
import librosa
import numpy as np
import tempfile
import subprocess
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# 设置 FFMPEG 路径
FFMPEG_PATH = r"D:\ffmpeg-7.1.1-full_build\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"

def load_audio(file_path, sr=None):
    """用 ffmpeg 转换任意格式到 wav，再交给 librosa"""
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_wav.close()

    try:
        # 使用 subprocess 调用 ffmpeg
        cmd = [
            FFMPEG_PATH,
            '-i', file_path,
            '-y',  # 覆盖输出文件
            '-ac', '1',  # 单声道
            '-ar', str(sr) if sr else '44100',  # 采样率
            '-f', 'wav',
            tmp_wav.name
        ]
        
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        y, sr = librosa.load(tmp_wav.name, sr=sr)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        raise
    finally:
        if os.path.exists(tmp_wav.name):
            os.remove(tmp_wav.name)
    return y, sr

# 1. 特征提取函数 - 增强版
def extract_features(file_path):
    y, sr = load_audio(file_path, sr=None)
    
    # 提取更多特征
    zcr = librosa.feature.zero_crossing_rate(y)
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rmse = librosa.feature.rms(y=y)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    
    # 提取更多统计特征
    features = {
        'zero_crossing_rate_mean': np.mean(zcr),
        'zero_crossing_rate_std': np.std(zcr),
        'spectral_centroid_mean': np.mean(spectral_centroid),
        'spectral_centroid_std': np.std(spectral_centroid),
        'spectral_bandwidth_mean': np.mean(spectral_bandwidth),
        'spectral_bandwidth_std': np.std(spectral_bandwidth),
        'rmse_mean': np.mean(rmse),
        'rmse_std': np.std(rmse),
        'spectral_rolloff_mean': np.mean(spectral_rolloff),
        'spectral_rolloff_std': np.std(spectral_rolloff),
        'spectral_contrast_mean': np.mean(spectral_contrast),
        'spectral_contrast_std': np.std(spectral_contrast),
        'chroma_mean': np.mean(chroma),
        'chroma_std': np.std(chroma),
        'duration': librosa.get_duration(y=y, sr=sr)
    }
    
    # 添加MFCC特征的均值和标准差
    for i in range(13):
        features[f'mfcc{i+1}_mean'] = np.mean(mfcc[i])
        features[f'mfcc{i+1}_std'] = np.std(mfcc[i])
    
    return features

# 2. 加载附件1数据
data = []
labels = []
file_names = []
base_path = r"C:\Users\Lenovo\Downloads\C题\附件1"

print("正在处理文件...")
processed_count = 0

# 先收集所有文件
all_files = []
for file in os.listdir(base_path):
    file_path = os.path.join(base_path, file)
    if os.path.isfile(file_path):
        all_files.append((file, file_path))

# 处理文件
for file, file_path in all_files:
    if file.startswith("音乐"):
        labels.append(1)
        file_type = "音乐"
    elif file.startswith("语音"):
        labels.append(0)
        file_type = "语音"
    else:
        # 对于其他文件，尝试根据文件名猜测类型
        if "音乐" in file or "music" in file.lower():
            labels.append(1)
            file_type = "音乐(猜测)"
        elif "语音" in file or "speech" in file.lower() or "voice" in file.lower():
            labels.append(0)
            file_type = "语音(猜测)"
        else:
            continue
    
    print(f"处理{file_type}文件: {file}")
        
    try:
        features = extract_features(file_path)
        data.append(features)
        file_names.append(file)
        processed_count += 1
        print(f"成功处理: {file} ({processed_count}/{len(all_files)})")
    except Exception as e:
        print(f"处理失败 {file}: {e}")
        if labels and len(labels) > len(data):
            labels.pop()
        continue

# 检查数据平衡性
if len(data) == 0:
    print("没有成功处理任何文件")
    exit()

print(f"\n总共处理了 {len(data)} 个文件")
print(f"音乐文件: {labels.count(1)} 个")
print(f"语音文件: {labels.count(0)} 个")

# 3. 将特征字典转换为数值数组
feature_names = list(data[0].keys())
X = np.array([[features[name] for name in feature_names] for features in data])
y = np.array(labels)

print(f"\n特征矩阵形状: {X.shape}")
print(f"特征数量: {len(feature_names)}")

# 训练分类模型
if len(set(labels)) > 1:  # 只有存在多种标签时才训练
    # 使用pipeline进行标准化和分类
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', RandomForestClassifier(
            n_estimators=50,  # 减少树的数量防止过拟合
            max_depth=10,      # 限制树深度
            min_samples_split=5,  # 增加最小分裂样本数
            min_samples_leaf=2,    # 增加最小叶子样本数
            max_features='sqrt',   # 限制特征数量
            random_state=42,
            class_weight='balanced'  # 处理类别不平衡
        ))
    ])
    
    # 交叉验证
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring='accuracy')
    
    print(f"交叉验证准确率: {np.mean(cv_scores):.4f} (±{np.std(cv_scores):.4f})")
    
    # 训练最终模型
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                        random_state=42, stratify=y)
    
    pipeline.fit(X_train, y_train)
    
    # 评估模型
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"测试集准确率: {accuracy:.4f}")
    
    # 显示详细分类报告
    print("\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=['语音', '音乐']))
    
    # 显示特征重要性
    feature_importances = pipeline.named_steps['classifier'].feature_importances_
    feature_importance_dict = dict(zip(feature_names, feature_importances))
    
    # 按重要性排序
    sorted_features = sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True)
    print("\nTop 10 重要特征:")
    for feature, importance in sorted_features[:10]:
        print(f"{feature}: {importance:.4f}")
    
    clf = pipeline
else:
    print("只有一种音频类型，无法训练分类模型")
    clf = None

# 4. 改进的参数推荐函数
def recommend_params(audio_path):
    if not os.path.exists(audio_path):
        print(f"文件不存在: {audio_path}")
        return None
        
    try:
        features_dict = extract_features(audio_path)
        
        # 如果没有训练好的模型，使用基于规则的简单分类
        if clf is None:
            # 简单的基于特征的规则
            zcr = features_dict['zero_crossing_rate_mean']
            spectral_centroid = features_dict['spectral_centroid_mean']
            
            # 音乐通常有较低的过零率和较高的频谱中心
            if zcr < 0.1 and spectral_centroid > 1000:
                is_music = 1
                predicted_type = "音乐"
            else:
                is_music = 0
                predicted_type = "语音"
        else:
            # 使用训练好的模型
            features_array = np.array([[features_dict[name] for name in feature_names]])
            is_music = clf.predict(features_array)[0]
            predicted_type = "音乐" if is_music == 1 else "语音"
        
        # 更精细的参数推荐
        if is_music:
            # 根据音乐特征推荐更合适的参数
            spectral_centroid = features_dict['spectral_centroid_mean']
            duration = features_dict['duration']
            
            if spectral_centroid > 2000:  # 高频内容丰富的音乐
                return {
                    "音频类型": predicted_type,
                    "采样率": 48000,
                    "比特深度": 24,
                    "格式": "FLAC",
                    "比特率": "无损",
                    "推荐理由": "高频丰富，建议使用高保真格式"
                }
            elif duration > 180:  # 长音乐
                return {
                    "音频类型": predicted_type,
                    "采样率": 44100,
                    "比特深度": 16,
                    "格式": "AAC",
                    "比特率": "256kbps",
                    "推荐理由": "较长音乐，平衡质量和文件大小"
                }
            else:
                return {
                    "音频类型": predicted_type,
                    "采样率": 44100,
                    "比特深度": 16,
                    "格式": "AAC",
                    "比特率": "192kbps",
                    "推荐理由": "标准音乐编码参数"
                }
        else:
            # 根据语音特征推荐参数
            zcr = features_dict['zero_crossing_rate_mean']
            duration = features_dict['duration']
            
            if zcr > 0.2:  # 语音中有较多噪声
                return {
                    "音频类型": predicted_type,
                    "采样率": 22050,
                    "比特深度": 16,
                    "格式": "MP3",
                    "比特率": "96kbps",
                    "推荐理由": "嘈杂语音，适当降低质量节省空间"
                }
            elif duration > 300:  # 长语音
                return {
                    "音频类型": predicted_type,
                    "采样率": 16000,
                    "比特深度": 16,
                    "格式": "OPUS",
                    "比特率": "32kbps",
                    "推荐理由": "长语音，使用高效编码格式"
                }
            else:
                return {
                    "音频类型": predicted_type,
                    "采样率": 16000,
                    "比特深度": 16,
                    "格式": "MP3",
                    "比特率": "128kbps",
                    "推荐理由": "标准语音编码参数"
                }
    except Exception as e:
        print(f"参数推荐失败: {e}")
        return None

# 测试文件
test_files = [
    "原始语音_48kHz_24bit.wav",
    "原始音乐_48kHz_24bit.wav",
    "语音_16000Hz_16bit.wav",
    "语音_44100Hz_16bit.wav",
    "音乐_44100Hz_16bit.wav",
    "语音_8000Hz_16bit.wav",
    "音乐_48000Hz_24bit.wav"
]

print("\n测试推荐参数:")
for test_file in test_files:
    test_path = os.path.join(base_path, test_file)
    if os.path.exists(test_path):
        print(f"\n测试文件: {test_file}")
        params = recommend_params(test_path)
        if params:
            for key, value in params.items():
                print(f"{key}: {value}")
        else:
            print("无法生成推荐参数")
    else:
        print(f"测试文件不存在: {test_file}")

# 保存特征数据供后续分析
if len(data) > 0:
    df = pd.DataFrame(data)
    df['label'] = labels
    df['filename'] = file_names
    df.to_csv('audio_features.csv', index=False, encoding='utf-8-sig')
    print("\n特征数据已保存到 audio_features.csv")