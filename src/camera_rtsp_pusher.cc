// Copyright (c) 2021 by Rockchip Electronics Co., Ltd. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/*-------------------------------------------
    双摄原始图像 RTSP 推流程序
    支持自定义分辨率和帧率

    用法:
      camera_rtsp_pusher [选项]

    参数（均可选）:
      -u0 <url>   Cam0 RTSP 推流地址（默认: rtsp://127.0.0.1:8554/cam0）
      -u1 <url>   Cam1 RTSP 推流地址（默认: rtsp://127.0.0.1:8554/cam1）
      -s <path>   视频源（默认: /dev/video0,/dev/video2）
                  支持: /dev/video0,/dev/video2  或  video.mp4
      -w <px>     宽度（默认: 1280）
      -h <px>     高度（默认: 720）
      -f <fps>    帧率（默认: 25）
      -j <n>      JPEG 质量 1-100（默认: 90）

    例:
      camera_rtsp_pusher                          # 默认: 1280x720@25fps 双摄
      camera_rtsp_pusher -w 1920 -h 1080 -f 30   # 1080p@30fps
      camera_rtsp_pusher -w 640 -h 480 -f 30      # 480p@30fps
      camera_rtsp_pusher -s /dev/video0           # 单摄，默认分辨率
      camera_rtsp_pusher -s video.mp4             # 视频文件推流
-------------------------------------------*/
#include <stdio.h>
#include <sys/time.h>
#include <thread>
#include <queue>
#include <vector>
#include <string>
#include <chrono>
#include <unistd.h>
#include <mutex>
#include <signal.h>
#include <getopt.h>

#include "opencv2/core/core.hpp"
#include "opencv2/highgui/highgui.hpp"
#include "opencv2/imgproc/imgproc.hpp"
#include "rtsp_mpp_sender.h"

static volatile bool g_running = true;
static void sig_handler(int) { g_running = false; }

struct CamConfig {
    int width  = 1280;
    int height = 720;
    int fps    = 25;
};

auto open_cam = [](const std::string& path, int w, int h, int fps) -> cv::VideoCapture {
    cv::VideoCapture c;
    bool is_cam = path.empty() || path == "0" ||
                  (path.size() >= 10 && path.compare(0, 10, "/dev/video") == 0);
    if (is_cam) {
        if (path.empty() || path == "0")
            c.open(0, cv::CAP_V4L2);
        else
            c.open(path, cv::CAP_V4L2);
    } else {
        c.open(path, cv::CAP_FFMPEG);
    }
    if (c.isOpened()) {
        c.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M','J','P','G'));
        c.set(cv::CAP_PROP_FRAME_WIDTH,  w);
        c.set(cv::CAP_PROP_FRAME_HEIGHT, h);
        c.set(cv::CAP_PROP_FPS, fps);
    }
    return c;
};

static void print_usage(const char* prog) {
    printf("用法: %s [选项]\n", prog);
    printf("\n推流地址:\n");
    printf("  -u0 <url>  Cam0 RTSP 地址（默认: rtsp://127.0.0.1:8554/cam0）\n");
    printf("  -u1 <url>  Cam1 RTSP 地址（默认: rtsp://127.0.0.1:8554/cam1）\n");
    printf("\n视频源:\n");
    printf("  -s <path>  摄像头或视频文件（默认: /dev/video0,/dev/video2）\n");
    printf("             例: /dev/video0,/dev/video2  或  video.mp4\n");
    printf("\n分辨率与帧率:\n");
    printf("  -w <px>    宽度  （默认: 1280）\n");
    printf("  -h <px>    高度  （默认: 720）\n");
    printf("  -f <fps>   帧率  （默认: 25）\n");
    printf("\n示例:\n");
    printf("  %s                         # 默认 1280x720@25fps 双摄\n", prog);
    printf("  %s -w 1920 -h 1080 -f 30  # 1080p@30fps\n", prog);
    printf("  %s -s /dev/video0         # 单摄\n", prog);
    printf("  %s -s video.mp4           # 视频文件推流\n", prog);
}

int main(int argc, char **argv)
{
    signal(SIGINT,  sig_handler);
    signal(SIGTERM, sig_handler);

    // 默认参数
    std::string rtsp_url0 = "rtsp://127.0.0.1:8554/cam0";
    std::string rtsp_url1 = "rtsp://127.0.0.1:8554/cam1";
    std::string video_path = "/dev/video0,/dev/video2";
    CamConfig cfg;

    // 解析命令行选项
    int opt;
    static struct option long_opts[] = {
        {"help", no_argument,       nullptr, 'H'},
        {nullptr, 0,                 nullptr,  0}
    };
    while ((opt = getopt_long(argc, argv, "Hu:u:s:w:h:f:", long_opts, nullptr)) != -1) {
        switch (opt) {
            case 'H':
                print_usage(argv[0]);
                return 0;
            case 'u':
                // 特殊情况: -u 同时设置两个 URL
                rtsp_url0 = optarg;
                if (optind < argc && argv[optind][0] != '-') {
                    rtsp_url1 = argv[optind++];
                }
                break;
            case '0':
                rtsp_url0 = optarg; break;
            case '1':
                rtsp_url1 = optarg; break;
            case 's':
                video_path = optarg; break;
            case 'w':
                cfg.width = std::atoi(optarg); break;
            case 'h':
                cfg.height = std::atoi(optarg); break;
            case 'f':
                cfg.fps = std::atoi(optarg); break;
            default:
                print_usage(argv[0]);
                return 1;
        }
    }

    // 如果还有非选项参数，作为视频源
    if (optind < argc && argv[optind][0] != '-') {
        video_path = argv[optind++];
    }

    // 解析视频源: 判断单摄/双摄
    std::string video_path0, video_path1;
    bool dual_cam = false;

    size_t comma = video_path.find(',');
    if (comma != std::string::npos) {
        video_path0 = video_path.substr(0, comma);
        video_path1 = video_path.substr(comma + 1);
        auto trim = [](std::string& s) {
            size_t a = s.find_first_not_of(" \t");
            if (a == std::string::npos) { s.clear(); return; }
            size_t b = s.find_last_not_of(" \t");
            s = s.substr(a, b - a + 1);
        };
        trim(video_path0); trim(video_path1);
        dual_cam = true;
    } else {
        video_path0 = video_path;
    }

    // 打开摄像头
    cv::VideoCapture cap0 = open_cam(video_path0, cfg.width, cfg.height, cfg.fps);
    if (!cap0.isOpened()) {
        printf("无法打开摄像头0: %s\n", video_path0.empty() ? "0" : video_path0.c_str());
        return -1;
    }
    int w0 = (int)cap0.get(cv::CAP_PROP_FRAME_WIDTH);
    int h0 = (int)cap0.get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps0 = cap0.get(cv::CAP_PROP_FPS);
    if (w0 <= 0 || h0 <= 0) { w0 = cfg.width; h0 = cfg.height; }
    if (fps0 <= 0 || fps0 > 120) fps0 = cfg.fps;
    printf("Cam0: %s  %dx%d  FPS=%.1f  (请求: %dx%d@%d)\n",
           video_path0.c_str(), w0, h0, fps0, cfg.width, cfg.height, cfg.fps);

    cv::VideoCapture cap1;
    int w1 = w0, h1 = h0;
    double fps1 = fps0;
    if (dual_cam) {
        cap1 = open_cam(video_path1, cfg.width, cfg.height, cfg.fps);
        if (!cap1.isOpened()) {
            printf("无法打开摄像头1: %s，使用单摄模式\n", video_path1.c_str());
            dual_cam = false;
        } else {
            w1 = (int)cap1.get(cv::CAP_PROP_FRAME_WIDTH);
            h1 = (int)cap1.get(cv::CAP_PROP_FRAME_HEIGHT);
            fps1 = cap1.get(cv::CAP_PROP_FPS);
            if (w1 <= 0 || h1 <= 0) { w1 = cfg.width; h1 = cfg.height; }
            if (fps1 <= 0 || fps1 > 120) fps1 = cfg.fps;
            printf("Cam1: %s  %dx%d  FPS=%.1f  (请求: %dx%d@%d)\n",
                   video_path1.c_str(), w1, h1, fps1, cfg.width, cfg.height, cfg.fps);
        }
    }

    // 初始化 RTSP 推流
    RtspMppSender* sender0 = new RtspMppSender();
    RtspMppSender* sender1 = dual_cam ? new RtspMppSender() : nullptr;

    bool ok0 = sender0->init(rtsp_url0.c_str(), w0, h0, (int)fps0);
    printf("Cam0 RTSP 推流 %s: %s\n", rtsp_url0.c_str(), ok0 ? "OK" : "失败");
    if (!ok0) { delete sender0; sender0 = nullptr; }

    bool ok1 = false;
    if (sender1) {
        ok1 = sender1->init(rtsp_url1.c_str(), w1, h1, (int)fps1);
        printf("Cam1 RTSP 推流 %s: %s\n", rtsp_url1.c_str(), ok1 ? "OK" : "失败");
        if (!ok1) { delete sender1; sender1 = nullptr; dual_cam = false; }
    }

    if (!sender0 && !sender1) {
        printf("错误: 所有 RTSP 推流初始化失败，退出\n");
        return -1;
    }

    struct timeval time;
    gettimeofday(&time, nullptr);
    auto initTime = time.tv_sec * 1000 + time.tv_usec / 1000;
    long push_time0 = initTime;
    long frames0 = 0, frames1 = 0;
    int push_count0 = 0, push_count1 = 0;

    printf("\n开始推流 [%dx%d@%d] ... 按 Ctrl+C 退出\n\n",
           w0, h0, (int)fps0);

    // 获取首帧确认实际分辨率
    cv::Mat grab0, frame0;
    if (!cap0.read(grab0)) { printf("Cam0 无法读取帧\n"); return -1; }
    int real_w0 = grab0.cols, real_h0 = grab0.rows;
    if (sender0 && (real_w0 != w0 || real_h0 != h0)) {
        printf("Cam0 实际分辨率 %dx%d，重新初始化推流...\n", real_w0, real_h0);
        sender0->destroy(); delete sender0;
        sender0 = new RtspMppSender();
        ok0 = sender0->init(rtsp_url0.c_str(), real_w0, real_h0, (int)fps0);
        printf("Cam0 RTSP 重新初始化: %s\n", ok0 ? "OK" : "失败");
        if (!ok0) { delete sender0; sender0 = nullptr; }
    }
    w0 = real_w0; h0 = real_h0;

    cv::Mat grab1, frame1;
    int real_w1 = w1, real_h1 = h1;
    if (dual_cam && sender1) {
        if (!cap1.read(grab1)) {
            printf("Cam1 无法读取帧，使用单摄模式\n");
            dual_cam = false;
        } else {
            real_w1 = grab1.cols; real_h1 = grab1.rows;
            if (real_w1 != w1 || real_h1 != h1) {
                printf("Cam1 实际分辨率 %dx%d，重新初始化推流...\n", real_w1, real_h1);
                sender1->destroy(); delete sender1;
                sender1 = new RtspMppSender();
                ok1 = sender1->init(rtsp_url1.c_str(), real_w1, real_h1, (int)fps1);
                printf("Cam1 RTSP 重新初始化: %s\n", ok1 ? "OK" : "失败");
                if (!ok1) { delete sender1; sender1 = nullptr; dual_cam = false; }
            }
            w1 = real_w1; h1 = real_h1;
        }
    }

    while (g_running) {
        if (!cap0.read(frame0)) { printf("Cam0 流结束\n"); break; }
        frames0++;
        if (sender0 && sender0->inited()) {
            sender0->push(frame0);
            push_count0++;
        }

        if (dual_cam && sender1 && sender1->inited()) {
            if (!cap1.read(frame1)) { printf("Cam1 流结束\n"); break; }
            frames1++;
            sender1->push(frame1);
            push_count1++;
        }

        gettimeofday(&time, nullptr);
        long now = time.tv_sec * 1000 + time.tv_usec / 1000;
        if (now - push_time0 >= 5000) {
            float elapsed = (now - push_time0) / 1000.0f;
            if (sender0) printf("Cam0: %.1f FPS (推流 %.1f FPS)  ", frames0 / elapsed, push_count0 / elapsed);
            if (dual_cam && sender1) printf("Cam1: %.1f FPS (推流 %.1f FPS)", frames1 / elapsed, push_count1 / elapsed);
            printf("\n");
            frames0 = frames1 = 0; push_count0 = push_count1 = 0;
            push_time0 = now;
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    gettimeofday(&time, nullptr);
    long total_ms = time.tv_sec * 1000 + time.tv_usec / 1000 - initTime;
    printf("\n平均 FPS: Cam0=%.1f  Cam1=%.1f\n",
           frames0 * 1000.0f / (total_ms + 1),
           frames1 * 1000.0f / (total_ms + 1));

    if (sender0) { sender0->destroy(); delete sender0; }
    if (sender1) { sender1->destroy(); delete sender1; }
    cap0.release();
    if (dual_cam) cap1.release();

    printf("退出\n");
    return 0;
}
