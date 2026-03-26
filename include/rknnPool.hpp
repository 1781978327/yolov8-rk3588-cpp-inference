#ifndef _RKNNPOOL_HPP
#define _RKNNPOOL_HPP

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <iostream>
#include <chrono>
#include "opencv2/opencv.hpp"
#include "opencv2/highgui.hpp"
#include "postprocess.h"
#include "rk_common.h"
#include "rknn_api.h"
#include "RgaUtils.h"
#include "im2d.h"
#include "rga.h"
#include "deepsort/include/deepsort.h"
#include "deepsort/include/track.h"
#include <mutex>

// forward declaration
class DeepSort;
class Track;

// coco_labels 根据模型实际类别数动态设置（默认2类）
static const char* coco_labels_fall_person[] = { "fall", "person" };
static const char* coco_labels_person[] = { "person" };
static const char** coco_labels = coco_labels_fall_person;
static int coco_class_num = 2;

class rknn_lite {
private:
    rknn_app_context_t app_ctx;
    int ret;

public:
    cv::Mat ori_img;
    DeepSort* tracker;

    rknn_lite(char* model_path, int core_id, DeepSort* tracker = nullptr);
    ~rknn_lite();
    int interf();
    int RGA_bgr_to_rgb(const cv::Mat& bgr_image, cv::Mat &rgb_image);
    int RGA_resize(const cv::Mat& src, cv::Mat& dst, int dst_width, int dst_height);
};

// 构造函数：初始化RKNN模型
rknn_lite::rknn_lite(char* model_path, int core_id, DeepSort* tracker) : tracker(tracker) {
    memset(&app_ctx, 0, sizeof(rknn_app_context_t));

    // 加载模型文件
    int model_data_size = 0;
    unsigned char* model_data = load_model(model_path, model_data_size);
    
    // 初始化RKNN上下文
    ret = rknn_init(&app_ctx.rknn_ctx, model_data, model_data_size, 0, NULL);
    free(model_data);
    if (ret < 0) {
        printf("rknn_init 错误 ret=%d\n", ret);
        exit(-1);
    }

    // 设置NPU核心掩码
    rknn_core_mask core_mask;
    switch(core_id % 3) {
        case 0: core_mask = RKNN_NPU_CORE_0; break;
        case 1: core_mask = RKNN_NPU_CORE_1; break;
        default: core_mask = RKNN_NPU_CORE_2;
    }
    ret = rknn_set_core_mask(app_ctx.rknn_ctx, core_mask);
    if (ret < 0) {
        printf("rknn_set_core_mask 错误 ret=%d\n", ret);
        exit(-1);
    }

    // 获取模型输入输出信息
    ret = rknn_query(app_ctx.rknn_ctx, RKNN_QUERY_IN_OUT_NUM, &app_ctx.io_num, sizeof(app_ctx.io_num));
    if (ret < 0) {
        printf("rknn_query io_num 错误 ret=%d\n", ret);
        exit(-1);
    }

    // 获取输入属性
    app_ctx.input_attrs = new rknn_tensor_attr[app_ctx.io_num.n_input];
    memset(app_ctx.input_attrs, 0, sizeof(rknn_tensor_attr) * app_ctx.io_num.n_input);
    for (uint32_t i = 0; i < app_ctx.io_num.n_input; i++) {
        app_ctx.input_attrs[i].index = i;
        ret = rknn_query(app_ctx.rknn_ctx, RKNN_QUERY_INPUT_ATTR, &(app_ctx.input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret < 0) {
            printf("rknn_query input_attrs 错误 ret=%d\n", ret);
            exit(-1);
        }
    }

    // 获取输出属性
    app_ctx.output_attrs = new rknn_tensor_attr[app_ctx.io_num.n_output];
    memset(app_ctx.output_attrs, 0, sizeof(rknn_tensor_attr) * app_ctx.io_num.n_output);
    for (uint32_t i = 0; i < app_ctx.io_num.n_output; i++) {
        app_ctx.output_attrs[i].index = i;
        ret = rknn_query(app_ctx.rknn_ctx, RKNN_QUERY_OUTPUT_ATTR, &(app_ctx.output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret < 0) {
            printf("rknn_query output_attrs 错误 ret=%d\n", ret);
            exit(-1);
        }
    }

    // 动态检测类别数：从 score 输出维度推断（YOLOv8: [1, 4+class_num, h, w]）
    // score 输出是 box_idx+1，维度顺序为 [n, (4+cls), h, w]
    int output_per_branch = app_ctx.io_num.n_output / 3;
    int score_idx = output_per_branch == 3 ? 1 : 0;  // box, score[, score_sum]
    int class_num = app_ctx.output_attrs[score_idx].dims[1] - 4;
    if (class_num < 1) class_num = 1;
    app_ctx.class_num = class_num;

    if (class_num == 1) {
        coco_labels = coco_labels_person;
        coco_class_num = 1;
        printf("检测到单类模型: person (class_num=1)\n");
    } else {
        coco_labels = coco_labels_fall_person;
        coco_class_num = 2;
        printf("检测到多类模型: fall, person (class_num=%d)\n", class_num);
    }

    // 检查量化类型
    if (app_ctx.output_attrs[0].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC && 
        app_ctx.output_attrs[0].type != RKNN_TENSOR_FLOAT16) {
        app_ctx.is_quant = true;
    } else {
        app_ctx.is_quant = false;
    }

    // 设置模型维度
    if (app_ctx.input_attrs[0].fmt == RKNN_TENSOR_NCHW) {
        app_ctx.model_channel = app_ctx.input_attrs[0].dims[1];
        app_ctx.model_height = app_ctx.input_attrs[0].dims[2];
        app_ctx.model_width = app_ctx.input_attrs[0].dims[3];
    } else {
        app_ctx.model_height = app_ctx.input_attrs[0].dims[1];
        app_ctx.model_width = app_ctx.input_attrs[0].dims[2];
        app_ctx.model_channel = app_ctx.input_attrs[0].dims[3];
    }
}

// 析构函数：释放资源
rknn_lite::~rknn_lite() {
    if (app_ctx.rknn_ctx != 0) {
        rknn_destroy(app_ctx.rknn_ctx);
    }
    if (app_ctx.input_attrs != nullptr) {
        delete[] app_ctx.input_attrs;
    }
    if (app_ctx.output_attrs != nullptr) {
        delete[] app_ctx.output_attrs;
    }
}

// BGR转RGB函数（使用RGA加速）
int rknn_lite::RGA_bgr_to_rgb(const cv::Mat& bgr_image, cv::Mat &rgb_image) {
    // 创建输出图像
    rgb_image.create(bgr_image.size(), bgr_image.type());
    
    rga_buffer_t src_img, dst_img;
    memset(&src_img, 0, sizeof(src_img));
    memset(&dst_img, 0, sizeof(dst_img));

    // 设置输入输出参数
    int src_width = bgr_image.cols;
    int src_height = bgr_image.rows;
    int dst_width = rgb_image.cols;
    int dst_height = rgb_image.rows;

    // 设置图像格式
    int src_format = RK_FORMAT_BGR_888;
    int dst_format = RK_FORMAT_RGB_888;

    // 包装图像数据到RGA缓冲区
    src_img = wrapbuffer_virtualaddr((void *)bgr_image.data, src_width, src_height, src_format);
    dst_img = wrapbuffer_virtualaddr((void *)rgb_image.data, dst_width, dst_height, dst_format);

    // 执行颜色空间转换
    IM_STATUS status = imcvtcolor(src_img, dst_img, src_format, dst_format);
    if (status != IM_STATUS_SUCCESS) {
        fprintf(stderr, "RGA BGR转RGB错误: %s\n", imStrError(status));
        return -1;
    }
    
    return 0;
}

// 图像缩放函数（使用RGA加速）
int rknn_lite::RGA_resize(const cv::Mat& src, cv::Mat& dst, int dst_width, int dst_height) {
    // 创建目标图像
    dst.create(dst_height, dst_width, src.type());
    
    rga_buffer_t src_img, dst_img;
    im_rect src_rect, dst_rect;
    
    memset(&src_img, 0, sizeof(src_img));
    memset(&dst_img, 0, sizeof(dst_img));
    memset(&src_rect, 0, sizeof(src_rect));
    memset(&dst_rect, 0, sizeof(dst_rect));

    // 设置图像格式
    int format = RK_FORMAT_RGB_888;  

    // 包装图像数据
    src_img = wrapbuffer_virtualaddr((void*)src.data, src.cols, src.rows, format);
    dst_img = wrapbuffer_virtualaddr((void*)dst.data, dst.cols, dst.rows, format);

    // 执行缩放操作
    IM_STATUS status = imresize(src_img, dst_img);
    if (status != IM_STATUS_SUCCESS) {
        fprintf(stderr, "RGA缩放错误: %s\n", imStrError(status));
        return -1;
    }
    
    return 0;
}

// 推理接口函数
int rknn_lite::interf() {
    cv::Mat img;
    // 使用RGA进行BGR到RGB转换
    if (RGA_bgr_to_rgb(ori_img, img) != 0) {
        printf("RGA BGR转RGB失败，回退到OpenCV\n");
        return -1;
    }
    
    int img_width = img.cols;
    int img_height = img.rows;
    
    // 准备输入张量
    rknn_input inputs[1];
    memset(inputs, 0, sizeof(inputs));
    inputs[0].index = 0;
    inputs[0].type = RKNN_TENSOR_UINT8;
    inputs[0].fmt = RKNN_TENSOR_NHWC;
    inputs[0].size = app_ctx.model_width * app_ctx.model_height * app_ctx.model_channel;
    
    // 使用RGA进行图像缩放
    cv::Mat resized_img;
    void* buf = nullptr;
    if (img_width != app_ctx.model_width || img_height != app_ctx.model_height) {
        if (RGA_resize(img, resized_img, app_ctx.model_width, app_ctx.model_height) != 0) {
            printf("RGA缩放失败，回退到OpenCV\n");
            cv::resize(img, resized_img, cv::Size(app_ctx.model_width, app_ctx.model_height));
        }
        buf = (void*)resized_img.data;
    } else {
        buf = (void*)img.data;
    }
    inputs[0].buf = buf;
    
    // 设置输入
    ret = rknn_inputs_set(app_ctx.rknn_ctx, app_ctx.io_num.n_input, inputs);
    if (ret < 0) {
        printf("rknn_inputs_set 错误 ret=%d\n", ret);
        return -1;
    }
    
    // 准备输出
    rknn_output outputs[app_ctx.io_num.n_output];
    memset(outputs, 0, sizeof(outputs));
    for (uint32_t i = 0; i < app_ctx.io_num.n_output; i++) {
        outputs[i].index = i;
        outputs[i].want_float = (!app_ctx.is_quant);
    }
    
    // 执行推理
    ret = rknn_run(app_ctx.rknn_ctx, nullptr);
    ret = rknn_outputs_get(app_ctx.rknn_ctx, app_ctx.io_num.n_output, outputs, NULL);
    
    // 后处理
    float scale_w = (float)app_ctx.model_width / img_width;
    float scale_h = (float)app_ctx.model_height / img_height;
    
    object_detect_result_list od_results;
    post_process(&app_ctx, outputs, BOX_THRESH, NMS_THRESH, scale_w, scale_h, &od_results);

// 全局 mutex，保护 DeepSort tracker 的并发访问
static std::mutex g_tracker_mutex;

    char text[256];

    // DeepSORT 跟踪（如果 tracker 已初始化）
    if (tracker != nullptr && od_results.count > 0) {
        vector<DetectBox> detections;
        for (int i = 0; i < od_results.count; i++) {
            object_detect_result* det_result = &(od_results.results[i]);
            DetectBox box;
            box.x1 = det_result->box.left;
            box.y1 = det_result->box.top;
            box.x2 = det_result->box.right;
            box.y2 = det_result->box.bottom;
            box.confidence = det_result->prop;
            box.classID = det_result->cls_id;
            detections.push_back(box);
        }
        std::lock_guard<std::mutex> lock(g_tracker_mutex);
        tracker->sort(img, detections);

        // 绘制绿色运动轨迹
        std::vector<Track> confirmed_tracks = tracker->get_confirmed_tracks();
        for (const Track& t : confirmed_tracks) {
            const auto& traj = t.get_trajectory();
            if (traj.size() < 2) continue;
            // 绘制轨迹折线
            for (size_t k = 1; k < traj.size(); k++) {
                cv::line(ori_img,
                    cv::Point((int)traj[k-1].first, (int)traj[k-1].second),
                    cv::Point((int)traj[k].first,   (int)traj[k].second),
                    cv::Scalar(0, 255, 0), 2);
            }
            // 轨迹起点画小圆点
            cv::circle(ori_img,
                cv::Point((int)traj.front().first, (int)traj.front().second),
                3, cv::Scalar(0, 255, 0), -1);
        }

        for (const auto& box : detections) {
            int x1 = (int)box.x1;
            int y1 = (int)box.y1;
            int x2 = (int)box.x2;
            int y2 = (int)box.y2;
            int track_id = (int)box.trackID;
            int cls_id = (int)box.classID;
            cv::rectangle(ori_img, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(255, 0, 0), 2);
            const char* lbl_prefix = (coco_class_num == 1) ? "ID" :
                ((cls_id == 0) ? "FALL" : "P");
            sprintf(text, "%s:%d %.1f%%", lbl_prefix, track_id, box.confidence * 100);
            int baseLine = 0;
            cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            int x = x1;
            int y = y1 - label_size.height - baseLine;
            if (y < 0) y = 0;
            if (x + label_size.width > ori_img.cols) x = ori_img.cols - label_size.width;
            cv::rectangle(ori_img, cv::Rect(cv::Point(x, y),
                          cv::Size(label_size.width, label_size.height + baseLine)),
                          cv::Scalar(255, 255, 255), -1);
            cv::putText(ori_img, text, cv::Point(x, y + label_size.height),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));
        }
    } else {
        // 原有绘制逻辑（无 tracker 时）
        for (int i = 0; i < od_results.count; i++) {
            object_detect_result* det_result = &(od_results.results[i]);
            int x1 = det_result->box.left;
            int y1 = det_result->box.top;
            int x2 = det_result->box.right;
            int y2 = det_result->box.bottom;
            cv::rectangle(ori_img, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(255, 0, 0));
            sprintf(text, "%s %.1f%%",
                    (det_result->cls_id >= 0 && det_result->cls_id < coco_class_num) ? coco_labels[det_result->cls_id] : "unknown",
                    det_result->prop * 100);
            int baseLine = 0;
            cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            int x = x1;
            int y = y1 - label_size.height - baseLine;
            if (y < 0) y = 0;
            if (x + label_size.width > ori_img.cols) x = ori_img.cols - label_size.width;
            cv::rectangle(ori_img, cv::Rect(cv::Point(x, y),
                          cv::Size(label_size.width, label_size.height + baseLine)),
                          cv::Scalar(255, 255, 255), -1);
            cv::putText(ori_img, text, cv::Point(x, y + label_size.height),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));
        }
    }
    
    // 释放输出
    ret = rknn_outputs_release(app_ctx.rknn_ctx, app_ctx.io_num.n_output, outputs);
    return 0;
}

#endif // _RKNNPOOL_HPP