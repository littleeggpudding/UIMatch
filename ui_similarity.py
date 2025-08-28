# import xml.etree.ElementTree as ET
# import re, json, io, os, base64
# import argparse, logging
# from PIL import Image, ImageDraw
# from llm_io import *
# import ast, time

import imagehash
from extract_ui import *
from skimage.metrics import structural_similarity as ssim
import numpy as np
import difflib
import math

# from ui_patch_validation import draw_ori_image_with_caption

def compute_ssim(image1, image2):
    image1 = image1.convert('L').resize((128, 128))
    image2 = image2.convert('L').resize((128, 128))
    arr1 = np.array(image1)
    arr2 = np.array(image2)
    score, _ = ssim(arr1, arr2, full=True)
    return round(score, 4)

def compute_xpath_similarity(xpath1, xpath2):
    """
    计算两个 XPath 字符串的相似度，使用 difflib 的序列匹配
    返回 [0,1] 区间，相似度越高越接近1
    """
    seq_matcher = difflib.SequenceMatcher(None, xpath1.replace('//','/'), xpath2.replace('//','/'))
    return round(seq_matcher.ratio(), 4)

def compute_bounds_similarity(ori_bounds, target_bounds, img_diag_norm=3000.0):
    """
    计算两个 bounds 的相似度（位置+尺寸差异），返回 [0,1]
    """
    try:
        x1_1, y1_1, x2_1, y2_1 = ori_bounds
        x1_2, y1_2, x2_2, y2_2 = target_bounds
    except:
        return 0.0

    # 位置中心点距离
    cx1, cy1 = (x1_1 + x2_1) / 2, (y1_1 + y2_1) / 2
    cx2, cy2 = (x1_2 + x2_2) / 2, (y1_2 + y2_2) / 2
    pos_dist = math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)

    # 尺寸差距
    w1, h1 = x2_1 - x1_1, y2_1 - y1_1
    w2, h2 = x2_2 - x1_2, y2_2 - y1_2
    size_dist = math.sqrt((w1 - w2) ** 2 + (h1 - h2) ** 2)

    # 总差值
    total_dist = pos_dist + size_dist

    # 转换为相似度（越小越相似，归一化）
    similarity = 1 - min(total_dist / img_diag_norm, 1.0)
    return round(similarity, 4)


def rank_all_componets(all_components_images_dict, ori_image_path, ori_gui_xpath, ori_gui_bounds, alpha, beta):
    """
    综合图像、XPath 路径和 bounds 相似度排序组件。
    alpha: 图像相似度权重
    beta: XPath 路径相似度权重
    1 - alpha - beta: bounds 相似度权重
    """
    ori_image = Image.open(ori_image_path)
    updated_dict = {}

    for xpath, info in all_components_images_dict.items():
        image_path = info.get("component_path")
        bounds_str = info.get("component_bounds")
        if not image_path or not bounds_str:
            continue

        # 图像相似度
        try:
            comp_image = Image.open(image_path)
            image_similarity = compute_ssim(ori_image, comp_image)
        except Exception as e:
            print(f"[图像处理失败] {xpath}: {e}")
            image_similarity = 0.0

        # XPath 路径相似度
        xpath_similarity = compute_xpath_similarity(ori_gui_xpath, xpath)

        # Bounds 相似度
        target_bounds = parse_bounds_str(bounds_str)
        bounds_similarity = compute_bounds_similarity(ori_gui_bounds, target_bounds)

        # 综合得分
        final_score = round(
            alpha * image_similarity +
            beta * xpath_similarity +
            (1 - alpha - beta) * bounds_similarity, 4
        )

        # 更新字典
        updated_info = dict(info)
        updated_info["similarity_score"] = image_similarity
        updated_info["xpath_similarity_score"] = xpath_similarity
        updated_info["bounds_similarity_score"] = bounds_similarity
        updated_info["final_score"] = final_score
        updated_dict[xpath] = updated_info

    return updated_dict

# def rank_all_componets(all_components_images_dict, ori_image_path, ori_gui_xpath, ori_gui_bounds, alpha=0.5):
#     """
#     综合图像和 XPath 相似度进行组件匹配排序。
#     alpha: 图像相似度权重（0~1），1-alpha 用于路径相似度。
#     """
#     ori_image = Image.open(ori_image_path)
#     updated_dict = {}

#     for xpath, info in all_components_images_dict.items():
#         image_path = info.get("component_path")
#         if not image_path:
#             continue

#         # 图像相似度
#         try:
#             comp_image = Image.open(image_path)
#             image_similarity = compute_ssim(ori_image, comp_image)
#         except Exception as e:
#             print(f"[图像处理失败] {xpath}: {e}")
#             image_similarity = 0.0

#         # XPath 路径相似度
#         xpath_similarity = compute_xpath_similarity(ori_gui_xpath, xpath)

#         # 综合得分
#         final_score = round(alpha * image_similarity + (1 - alpha) * xpath_similarity, 4)

#         # 更新信息
#         updated_info = dict(info)
#         updated_info["similarity_score"] = image_similarity
#         updated_info["xpath_similarity_score"] = xpath_similarity
#         updated_info["final_score"] = final_score
#         updated_dict[xpath] = updated_info

#     return updated_dict

def is_blank_image(image: Image.Image) -> bool:
    """
    判断图像是否为空白（纯色）。
    如果只有一种颜色，返回 True。
    """
    colors = image.getcolors(maxcolors=image.size[0] * image.size[1])
    return colors is not None and len(colors) == 1

def extract_selected_components_bounds_images(components_dict, screenshot_path, output_dir):
    """
    截取每个 selected_size_gui_components_dict 中组件的图像区域。
    参数:
        components_dict: {xpath: bounds_str}
        screenshot_path: 原始屏幕图像路径
        output_dir: 输出目录
    返回:
        images_dict: {xpath: {'component_path': path, 'component_bounds': bounds}}
    """
    try:
        image = Image.open(screenshot_path)
    except Exception as e:
        print(f"无法打开图像文件 {screenshot_path}: {e}")
        return {}
    
    # 获取原始图像尺寸
    img_width, img_height = image.size
    images_dict = {}
    
    os.makedirs(output_dir, exist_ok=True)
    
    image_no = 0
    for xpath, bounds_str in components_dict.items():
        image_no += 1
        parsed = parse_bounds_str(bounds_str)
        if not parsed:
            print(f"无法解析bounds字符串: {bounds_str}")
            continue
        
        x1, y1, x2, y2 = parsed
        
        # 验证和修正坐标边界
        # 确保坐标不为负数
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = max(0, x2)
        y2 = max(0, y2)
        
        # 确保坐标不超出图像边界
        x1 = min(x1, img_width)
        y1 = min(y1, img_height)
        x2 = min(x2, img_width)
        y2 = min(y2, img_height)
        
        # 确保x2 > x1 和 y2 > y1，避免无效的裁剪区域
        if x2 <= x1 or y2 <= y1:
            # print(f"无效的裁剪区域: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
            continue
        
        # 检查裁剪区域是否太小（可选）
        if (x2 - x1) < 1 or (y2 - y1) < 1:
            # print(f"裁剪区域太小: width={x2-x1}, height={y2-y1}")
            continue
        
        try:
            # 裁剪图像区域
            cropped = image.crop((x1, y1, x2, y2))

            # 判断是否空白（纯色图像）
            if is_blank_image(cropped):
                # print(f"元素 {xpath} 是纯色图像，跳过。")
                continue
            
            # 保存图像到本地
            filename = f"{image_no}.png"
            save_path = os.path.join(output_dir, filename)
            cropped.save(save_path)
            
            images_dict[xpath] = {
                'component_path': save_path,
                'component_bounds': bounds_str
            }
            
        except Exception as e:
            print(f"处理组件 {xpath} 时出错: {e}")
            print(f"原始坐标: x1={parsed[0]}, y1={parsed[1]}, x2={parsed[2]}, y2={parsed[3]}")
            print(f"修正后坐标: x1={x1}, y1={y1}, x2={x2}, y2={y2}")
            print(f"图像尺寸: {img_width}x{img_height}")
            continue
    
    return images_dict

# def extract_selected_components_bounds_images(components_dict, screenshot_path, output_dir):
#     """
#     截取每个 selected_size_gui_components_dict 中组件的图像区域。
#     参数:
#         components_dict: {xpath: bounds_str}
#         screenshot_path: 原始屏幕图像路径
#     返回:
#         images_dict: {xpath: PIL.Image 对象}
#     """
#     image = Image.open(screenshot_path)
#     images_dict = {}

#     os.makedirs(output_dir, exist_ok=True)

#     image_no = 0
#     for xpath, bounds_str in components_dict.items():
#         image_no += 1
#         parsed = parse_bounds_str(bounds_str)
#         if not parsed:
#             continue

#         x1, y1, x2, y2 = parsed

#         # 裁剪图像区域
#         cropped = image.crop((x1, y1, x2, y2))

#         # 保存图像到本地
#         filename =  f"{image_no}.png"
#         save_path = os.path.join(output_dir, filename)
#         cropped.save(save_path)
#         images_dict[xpath] = {}
#         images_dict[xpath]['component_path'] = save_path
#         images_dict[xpath]['component_bounds'] = bounds_str

#     return images_dict

def parse_bounds_str(bounds_str):
    """将 bounds 字符串 [x1,y1][x2,y2] 转换为 (x1, y1, x2, y2)"""
    match = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", bounds_str)
    if match:
        return tuple(map(int, match.groups()))
    return None

def selected_size_gui_components(ori_gui_position, all_gui_components_dict, tolerance):
    """
    选出与原始组件大小相近的 UI 组件（宽高误差在 ±tolerance 范围内）
    """
    selected = {}
    x1, y1, x2, y2 = ori_gui_position
    ori_width = x2 - x1
    ori_height = y2 - y1

    for xpath, bounds_str in all_gui_components_dict.items():
        parsed = parse_bounds_str(bounds_str)
        if not parsed:
            continue

        cx1, cy1, cx2, cy2 = parsed
        width = cx2 - cx1
        height = cy2 - cy1

        # 判断宽度和高度是否都在允许误差范围内
        if (
            abs(width - ori_width) / ori_width <= tolerance and
            abs(height - ori_height) / ori_height <= tolerance
        ):
            selected[xpath] = bounds_str

    return selected

def extract_all_gui_components_from_json(ui_json_file_path): 
    """
    遍历 JSON UI 树，提取所有 clickable 或 longClickable 为 true 的组件的 xpath 和 bounds。
    返回：dict，形如 {xpath: bounds}
    """
    result = {}
    ui_json = read_json(ui_json_file_path)

    def traverse_with_xpath(node, xpath):
        """使用完整xpath进行遍历"""
        attrs = node.get("attributes", {})
        bounds = attrs.get("bounds")
        clickable = attrs.get("clickable", "false")
        long_clickable = attrs.get("longClickable", "false")
        checkable = attrs.get("checkable", "false")
        visible = attrs.get("visible", "false")
        type = attrs.get("type")
        enabled = attrs.get("enabled", "true")  # 新增：检查是否启用

        

         
        # 只要 clickable 或 longClickable 有一个为 "true"，就保留
        # (clickable == "true" or long_clickable == "true") and
        
        if bounds and visible == "true" and enabled == "true":
            
            # result[xpath] = bounds
            if clickable == "true" or long_clickable == "true" or checkable == "true" :
                result[xpath] = bounds
            
            ui_type_list = ["Image","Text","Checkbox","Radio","List","Item","Icon","SymbolGlyph","Column"]
            if type in ui_type_list:
                # 新增：对Text类型的额外检查
                if type == "Text":
                    text_content = attrs.get("text", "").strip()
                    content_desc = attrs.get("content-desc", "").strip()
                    # 过滤掉空文本
                    if not text_content and not content_desc:
                        pass
                    else:
                        result[xpath] = bounds
                else:
                    
                    result[xpath] = bounds
                
        

        # 遍历子节点
        children = node.get("children", [])
        if children:
            type_counts = {}
            for child in children:
                child_type = child.get("attributes", {}).get("type", "unknown")
                type_counts[child_type] = type_counts.get(child_type, 0) + 1

            type_indices = {}
            for child in children:
                child_type = child.get("attributes", {}).get("type", "unknown")
                current_index = type_indices.get(child_type, 0)
                type_indices[child_type] = current_index + 1

                if type_counts[child_type] > 1:
                    child_xpath = f"{xpath}/{child_type}[{current_index}]"
                else:
                    child_xpath = f"{xpath}/{child_type}"

                traverse_with_xpath(child, child_xpath)

    # 根节点处理
    if "children" in ui_json:
        root_children = ui_json.get("children", [])
        root_type_counts = {}
        for child in root_children:
            child_type = child.get("attributes", {}).get("type", "unknown")
            root_type_counts[child_type] = root_type_counts.get(child_type, 0) + 1

        root_type_indices = {}
        for child in root_children:
            child_type = child.get("attributes", {}).get("type", "unknown")
            current_index = root_type_indices.get(child_type, 0)
            root_type_indices[child_type] = current_index + 1

            if root_type_counts[child_type] > 1:
                root_xpath = f"/root/{child_type}[{current_index}]"
            else:
                root_xpath = f"/root/{child_type}"

            traverse_with_xpath(child, root_xpath)
    else:
        root_type = ui_json.get("attributes", {}).get("type", "root")
        traverse_with_xpath(ui_json, f"/{root_type}")

    return result

# def extract_all_gui_components_from_json(ui_json_file_path): 
#     """
#     遍历 JSON UI 树，提取所有组件的 xpath 和 bounds。
#     返回：dict，形如 {xpath: bounds}
#     """
#     result = {}
#     ui_json = read_json(ui_json_file_path)

#     def traverse_with_xpath(node, xpath):
#         """使用完整xpath进行遍历"""
#         attrs = node.get("attributes", {})
#         bounds = attrs.get("bounds")
        
#         # 添加到结果中（如果有bounds信息）
#         if bounds:
#             result[xpath] = bounds

#         # 遍历子节点
#         children = node.get("children", [])
#         if children:
#             # 统计同类型子节点数量
#             type_counts = {}
#             for child in children:
#                 child_type = child.get("attributes", {}).get("type", "unknown")
#                 type_counts[child_type] = type_counts.get(child_type, 0) + 1

#             # 为每种类型的节点分配索引（从0开始）
#             type_indices = {}
#             for child in children:
#                 child_type = child.get("attributes", {}).get("type", "unknown")
#                 # 获取当前类型的索引，从0开始
#                 current_index = type_indices.get(child_type, 0)
#                 type_indices[child_type] = current_index + 1
                
#                 # 构建子节点xpath
#                 if type_counts[child_type] > 1:
#                     child_xpath = f"{xpath}/{child_type}[{current_index}]"
#                 else:
#                     child_xpath = f"{xpath}/{child_type}"
                
#                 # 递归处理
#                 traverse_with_xpath(child, child_xpath)

#     # 处理JSON结构 - 关键修改在这里
#     if "children" in ui_json:
#         # JSON根节点包含children数组，需要遍历所有子节点
#         root_children = ui_json.get("children", [])
        
#         # 统计根级别的同类型节点数量
#         root_type_counts = {}
#         for child in root_children:
#             child_type = child.get("attributes", {}).get("type", "unknown")
#             root_type_counts[child_type] = root_type_counts.get(child_type, 0) + 1
        
#         # 为每个根级别的子节点分配索引并遍历（从0开始）
#         root_type_indices = {}
#         for child in root_children:
#             child_type = child.get("attributes", {}).get("type", "unknown")
#             # 获取当前类型的索引，从0开始
#             current_index = root_type_indices.get(child_type, 0)
#             root_type_indices[child_type] = current_index + 1
            
#             # 构建根级别xpath
#             if root_type_counts[child_type] > 1:
#                 root_xpath = f"/root/{child_type}[{current_index}]"
#             else:
#                 root_xpath = f"/root/{child_type}"
            
#             # 开始遍历这个根节点
#             traverse_with_xpath(child, root_xpath)
#     else:
#         # 如果JSON本身就是一个节点
#         root_type = ui_json.get("attributes", {}).get("type", "root")
#         traverse_with_xpath(ui_json, f"/{root_type}")

#     return result



# def extract_all_gui_components_from_json(ui_json_file_path): 
#     """
#     遍历 JSON UI 树，提取所有组件的 xpath 和 bounds。
#     返回：dict，形如 {xpath: bounds}
#     """
#     result = {}
#     ui_json = read_json(ui_json_file_path)

#     def traverse(node, path_parts, sibling_counter):
#         attrs = node.get("attributes", {})
#         bounds = attrs.get("bounds")
#         node_type = attrs.get("type", "unknown")

#         # 当前节点在其父节点中的计数编号（从 0 开始）
#         count = sibling_counter.get(node_type, 0)
#         sibling_counter[node_type] = count + 1

#         # XPath 子节点格式：NavBar 或 NavBar[1]
#         current_label = node_type if count == 0 else f"{node_type}[{count}]"
#         current_path = path_parts + [current_label]
#         full_xpath = "/" + "/".join(current_path)

#         if bounds:
#             result[full_xpath] = bounds

#         # 遍历子节点
#         children = node.get("children", [])
#         type_counter = {}
#         for child in children:
#             traverse(child, current_path, type_counter)

#     # 从根开始，根标记为 /root（不带 [1]）
#     traverse(ui_json, ["root"], {})

#     return result


def ori_ui_extract(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path):
    # 1. 加载 JSON 文件
    ori_xml_file = load_ui_json(ori_xml_file_path)
    # 2. 指定路径
    ori_xpath_file = read_txt(ori_xpath_file_path)
    # 3. 查找目标控件
    element = find_element_by_full_path(ori_xml_file, ori_xpath_file)

    # print(element)
    # print(ui_key, ui_id)
    # 4. 打印结果
    if element:
        bounds = element.get("attributes", {}).get("bounds")
        print("找到旧版本控件 bounds:", bounds)
        parsed = parse_bounds(bounds)
        if parsed:
            x1, y1, x2, y2 = parsed
            print(f"旧版本控件位于: 左上({x1},{y1}) 右下({x2},{y2})")
    else:
        print("未找到指定路径的控件")
    # 5.绘制控件位置
    image_highlight, image_path = draw_image(ori_screenshot_path, x1, y1, x2, y2)
    # image_highlight, image_path = draw_ori_image_with_caption(ori_screenshot_path, x1, y1, x2, y2)

    # 6.提取控件位置
    image_ui = Image.open(ori_screenshot_path)
    cropped_component = image_ui.crop((x1, y1, x2, y2))  # 左、上、右、下
    component_path = image_path.replace('_highlight.', '_component.')
    cropped_component.save(component_path)

    return parsed, image_highlight, image_path, cropped_component, component_path, ori_xpath_file

def natural_sort_key(s):
    """支持 test0, test1, test10 这种自然排序"""
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', s)]

def sort_by_ui_similarity():

    patch_dict = {}

    # task_instances = sorted(os.listdir(args.task_dir))
    task_instances = sorted(os.listdir(args.task_dir), key=natural_sort_key)
    success_fixes = 0
    match_cases = 0
    match_casse_index = 0
    

    print(task_instances)


    for instance_no, instance in enumerate(task_instances):
        # if instance == 'a7615de7a6c8457b894cdf7ba54cb0a1':
        #     pass
        # else:
        #     continue

        print(f'{instance_no+1}/{len(task_instances)} - {instance}')
        logger.info(f'{instance_no+1}/{len(task_instances)} - {instance}')

        instance_path = os.path.join(args.task_dir, instance)
        print(instance_path)
        logger.info(f'{instance_path}')


        ori_file_lists = [file_name for file_name in os.listdir(instance_path) if 'original.' in file_name and 'highlight' not in file_name]
        ori_screenshot_file_name = [file_name for file_name in ori_file_lists if '.png' in file_name or '.jpeg' in file_name]
        ori_screenshot_path = os.path.join(instance_path, ori_screenshot_file_name[0])
        ori_xml_file_path = os.path.join(instance_path, "original.json")
        ori_xpath_file_path = os.path.join(instance_path, "original.txt")

        pre_file_path = os.path.join(instance_path, args.output_dir, "pre_result.json")
        # tgt_file_path = os.path.join(instance_path, "result.txt")

        tgt_file_path = os.path.join(instance_path, "result.txt")
        if os.path.exists(tgt_file_path):
            pass
        else:
            tgt_file_path = os.path.join(instance_path, "target.txt")
        

        update_screenshot_lists = sorted([file_name for file_name in os.listdir(instance_path) if '.jpeg' in file_name and 'highlight' not in file_name and 'original' not in file_name])
        update_screenshot_path = os.path.join(instance_path, update_screenshot_lists[0])
        update_xml_file_path = os.path.join(instance_path, update_screenshot_lists[0].replace('.jpeg', '.json'))
        
        tgt_gui_position, tgt_gui_xpath = tgt_ui_position(update_screenshot_path, update_xml_file_path, tgt_file_path)
        tgt_gui_bounds_list = list(tgt_gui_position)
        tgt_gui_bounds = f'[{tgt_gui_bounds_list[0]},{tgt_gui_bounds_list[1]}][{tgt_gui_bounds_list[2]},{tgt_gui_bounds_list[3]}]'

        ori_gui_position, ori_image_highlight, ori_image_highlight_path, ori_image_component, ori_image_component_path, ori_gui_xpath = ori_ui_extract(ori_screenshot_path, ori_xml_file_path, ori_xpath_file_path)
        ori_gui_bounds_list = list(ori_gui_position)
        ori_gui_bounds = f'[{ori_gui_bounds_list[0]},{ori_gui_bounds_list[1]}][{ori_gui_bounds_list[2]},{ori_gui_bounds_list[3]}]'
        logger.info(f'原始UI组件的Bounds:{ori_gui_bounds}')
        logger.info(f'原始UI组件的XPath:{ori_gui_xpath}')
        # logger.info(f'原始标记UI组件的图像文件路径:{ori_image_highlight_path}')
        # logger.info(f'原始提取UI组件的图像文件路径:{ori_image_component_path}')

        logger.info(f'目标UI组件的Bounds:{tgt_gui_bounds}')
        logger.info(f'目标UI组件的XPath:{tgt_gui_xpath}')

        # 从xml文件中解析并提取所有的ui组件的xpath及bounds，并存储到一个dict返回
        all_gui_components_dict = extract_all_gui_components_from_json(update_xml_file_path)
        all_gui_components_dict_file_path = update_xml_file_path.replace('.json','_all_components.json')
        # save_json_file(all_gui_components_dict_file_path, all_gui_components_dict)

        # 从all_gui_components_dict中筛选出与原始UI组件的Bounds:{ori_gui_position}大小形状相近的组件，并存储到selected_size_gui_components_dict中
        selected_size_gui_components_dict = selected_size_gui_components(ori_gui_position, all_gui_components_dict, args.tolerance)
        # selected_size_gui_components_dict = all_gui_components_dict
        selected_size_gui_components_dict_file_path = update_xml_file_path.replace('.json','_selected_size_components.json')
        # save_json_file(selected_size_gui_components_dict_file_path, selected_size_gui_components_dict)

        # 根据筛选出来的selected_size_gui_components_dict的数据，逐个遍历筛选组件的bounds并截取该组件的ui图像。update_screenshot_path是整个屏幕截图的图像文件，你需要截取到每个组件的范围图像
        components_images_dir = os.path.join(instance_path, 'components_images')
        all_selected_gui_components_images_dict = extract_selected_components_bounds_images(selected_size_gui_components_dict, update_screenshot_path, components_images_dir)
        all_selected_gui_components_images_dict_file_path = update_xml_file_path.replace('.json','_selected_size_components_images.json')
        # save_json_file(all_selected_gui_components_images_dict_file_path, all_selected_gui_components_images_dict)


        # 遍历all_selected_gui_components_images_dict中每个组件图像，并将每个组件图像与原始组件图像ori_image_highlight_path进行相似度比对
        # 计算两个组件的相似度，并根据相似度对所有all_selected_gui_components_images_dict中的组件进行排序
        components_similarity_dict = rank_all_componets(all_selected_gui_components_images_dict, ori_image_component_path, ori_gui_xpath, ori_gui_bounds, args.alpha, args.beta)
        # 按 final_score 降序排序
        sorted_components_similarity_dict = dict(
            sorted(
                components_similarity_dict.items(),
                key=lambda item: item[1]['final_score'],
                reverse=True
            )
        )
        components_similarity_dict_file_path = update_xml_file_path.replace('.json','_selected_size_components_images_similarity.json')
        save_json_file(components_similarity_dict_file_path, sorted_components_similarity_dict)

        # 查看前5个最相似的组件

        match_result = ''
        # save candidate patches
        patch_dict[instance] = {}
        bounds_list = []
        first_bounds_list = []
        first_bounds_index = 0

        for index, components_xpath in enumerate(sorted_components_similarity_dict.keys()):

            if index >= args.top_n:
                break
            else:
                # print(components_xpath)
                sorted_components_similarity_dict[components_xpath]

                component_bounds = sorted_components_similarity_dict[components_xpath]['component_bounds']
                component_path = sorted_components_similarity_dict[components_xpath]['component_path']
                logger.info(f'候选UI组件的Bounds:{component_bounds}')
                logger.info(f'候选UI组件的XPath:{components_xpath}')

                if component_bounds not in bounds_list:
                    patch_dict[instance][index] = {}
                    patch_dict[instance][index]['bounds'] = component_bounds
                    patch_dict[instance][index]['xpath'] = components_xpath
                    patch_dict[instance][index]['component'] = component_path

                bounds_list.append(component_bounds)
                
                
                # print(tgt_gui_bounds, component_bounds)
                if tgt_gui_bounds == component_bounds:
                    logger.info('SUCCESS')
                    logger.info(f'PATCH INDEX: {len(bounds_list)}')
                    match_result = 'SUCCESS'
                    first_bounds_list.append(component_bounds)
                    if len(first_bounds_list) == 1:
                        match_casse_index += len(bounds_list)
                        first_bounds_index = len(bounds_list)

        if match_result == 'SUCCESS':
            match_cases += 1
            logger.info(f'SUCCESS PATCH INDEX: {first_bounds_index}')
        

    

    print(f'{match_cases}/{len(task_instances)}')
    logger.info(f'正确匹配的占比: {match_cases}/{len(task_instances)}')
    logger.info(f'正确补丁的平均位置: {match_casse_index/match_cases}, 总位置: {match_casse_index}')

    save_json_file(os.path.join(args.patch_dir, f'ranked_patches_similarity(image-{args.alpha}_xpath-{args.beta}_bounds-{1-args.alpha-args.beta})_top-{args.top_n}.json'), patch_dict)
        
    

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="run")
    parser.add_argument("--output_dir", type=str, default="result")
    parser.add_argument("--output_file", type=str, default="outputs.jsonl")
    # parser.add_argument("--base_model", type=str, default="gpt-4.1-mini")
    # parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    # parser.add_argument("--base_model", type=str, default="qwen2.5-vl-72b-instruct")

    parser.add_argument("--tolerance", type=float, default=2)
    parser.add_argument("--top_n", type=int, default=100)

    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.6)
    """
    综合图像、XPath 路径和 bounds 相似度排序组件。
    alpha: 图像相似度权重
    beta: XPath 路径相似度权重
    1 - alpha - beta: bounds 相似度权重
    """
    

    parser.add_argument("--task_dir", type=str, default=r"0808data_32b/should_find")
    parser.add_argument("--patch_dir", type=str, default=r"0808data_32b/")

    return parser.parse_args()

if __name__ == "__main__":

    args = get_args()

    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
        filename=f'ui_similarity(image-{args.alpha}_xpath-{args.beta}_bounds-{1-args.alpha-args.beta})_top-{args.top_n}.log',   # 设置日志文件路径
        filemode='w',  # 可选: 'w' 表示每次运行覆盖，'a' 表示追加
        encoding='utf-8'  # ✅ 添加这一行解决乱码问题
    )

    logger = logging.getLogger(__name__)

    logger.info(args)

    sort_by_ui_similarity()

