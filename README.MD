# 项目介绍
本存储库是针对UI组件匹配项目的基于LLM的原生UI匹配方法实现。
接下来，对如何运行该存储库的代码进行说明。

# 如何使用


## 安装依赖

进入项目根目录，运行：

```bash
pip install -r requirements.txt
```

这将安装相关的依赖。

## 运行代码

### 1 数据准备
在运行代码之前，确保将测试数据集路径正确配置。
这里我提供了测试数据集的示例，我将测试数据集放置在：
```bash
/UIMatch_Project/自适应场景数据_20241129/dev_dataset/should_find
```
该路径下放置了一些测试例子，如下所示：
```bash
.
├── 0a82d28c2a2c44edaf72a78f78cae6e9
│   ├── 1258918f6c594449a0a24a9045514f17.jpeg   # 新版本/平台/设备的屏幕截图
│   ├── 1258918f6c594449a0a24a9045514f17.json   # 新版本/平台/设备的屏幕截图的Xpath文件
│   ├── original.json # 旧版本/平台/设备的屏幕截图的Xpath文件
│   ├── original.png  # 旧版本/平台/设备的屏幕截图
│   ├── original.txt  # 旧版本/平台/设备的原始组件
│   └── result.txt    # 新版本/平台/设备的目标组件
```

### 2 参数配置
请在'ui_patch_validation.py'中配置相关模型及API密钥，例如:
```python
    parser.add_argument("--base_model", type=str, default="qwen2.5-vl-72b-instruct")
    parser.add_argument("--qwen_api_key", type=str, default="xxxxxxxxxxxxxxxxxxxxx")
    parser.add_argument("--task_dir", type=str, default=r"自适应场景数据_20241129/dev_dataset/should_find")
```
依次替换成你使用的基础模型base_model，千问模型api，以及测试数据集的目录路径。

### 3 代码运行
执行以下命令来实时模型推理：
```bash
python ui_patch_validation.py
```

### 4 查看结果
代码运行完毕，模型推理的结果会存储至根目录下.log日志文件，并且在每个测试数据case下创建.json文件保存结果。

例如, '0a82d28c2a2c44edaf72a78f78cae6e9'的匹配结果存储在:
```bash
UIMatch_Project/自适应场景数据_20241129/dev_dataset/should_find/0a82d28c2a2c44edaf72a78f78cae6e9/result_qwen2.5-vl-72b-instruct/val_result_dict.json
```
.json文件中记录了LLM预测的目标组件的bounds/xpath属性，以及目标组件在屏幕截图上对应的ID。
```json
{
    "component_no": "14",
    "bounds": "[233,1783][563,1846]",
    "xpath": "/root/root/Tabs/Swiper/TabContent/__Common__/Stack/Scroll/Column/Column/__Common__[6]/Row/Row/Text"
}
```

如下图所示，模型预测的目标组件为 14：

<p align="center">
  <img src="自适应场景数据_20241129/dev_dataset/should_find/0a82d28c2a2c44edaf72a78f78cae6e9/1258918f6c594449a0a24a9045514f17_marked_components_highlight.jpeg" width="60%">
</p>

