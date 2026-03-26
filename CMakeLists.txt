cmake_minimum_required(VERSION 3.4.1)

project(rknn_yolov8_demo)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "-pthread")

# Eigen3
if(NOT EIGEN3_INCLUDE_DIR)
  find_path(EIGEN3_INCLUDE_DIR NAMES Eigen/Core PATHS /usr/include/eigen3 /usr/local/include NO_DEFAULT_PATH)
endif()
if(NOT EIGEN3_INCLUDE_DIR)
  find_path(EIGEN3_INCLUDE_DIR NAMES Eigen/Core)
endif()
if(NOT EIGEN3_INCLUDE_DIR)
  message(FATAL_ERROR "Eigen3 not found. Please install libeigen3-dev.")
endif()

# skip 3rd-party lib dependencies
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--allow-shlib-undefined")

# install target and libraries
set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR}/install/rknn_yolov8_demo_${CMAKE_SYSTEM_NAME})

set(CMAKE_SKIP_INSTALL_RPATH FALSE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)
set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")

# rknn api
set(RKNN_API_PATH ${CMAKE_SOURCE_DIR}/../../runtime/RK3588/${CMAKE_SYSTEM_NAME}/librknn_api)
set(LIB_ARCH aarch64)
set(RKNN_RT_LIB ${CMAKE_SOURCE_DIR}/include/librknnrt.so)
include_directories(${RKNN_API_PATH}/include)
include_directories(${CMAKE_SOURCE_DIR}/include/3rdparty)

# opencv: 优先使用系统 OpenCV（解决 3rdparty 架构不匹配）
find_package(OpenCV QUIET)
if(OpenCV_FOUND)
  message(STATUS "Using system OpenCV: ${OpenCV_VERSION}")
  include_directories(${OpenCV_INCLUDE_DIRS})
  set(OpenCV_INSTALL_LIBS "")
else()
  set(OpenCV_PATH ${CMAKE_SOURCE_DIR}/include/3rdparty/opencv)
  set(OpenCV_LIBS
    ${OpenCV_PATH}/lib/libopencv_core.so
    ${OpenCV_PATH}/lib/libopencv_highgui.so
    ${OpenCV_PATH}/lib/libopencv_imgproc.so
    ${OpenCV_PATH}/lib/libopencv_videoio.so
    ${OpenCV_PATH}/lib/libopencv_imgcodecs.so
  )
  set(OpenCV_INSTALL_LIBS ${OpenCV_LIBS})
  include_directories(${OpenCV_PATH}/include/opencv4)
  message(STATUS "Using bundled OpenCV")
endif()

# rga
set(RGA_PATH ${CMAKE_SOURCE_DIR}/include/3rdparty/rga/RK3588)
set(LIB_ARCH aarch64)
set(RGA_LIB ${RGA_PATH}/lib/Linux/${LIB_ARCH}/librga.so)
include_directories( ${RGA_PATH}/include)
set(CMAKE_INSTALL_RPATH "lib")

# optional: FFmpeg with rkmpp for RTSP hardware encoding
if(FFMPEG_RKMPP_ROOT)
  set(FFMPEG_RKMPP_INCLUDE "${FFMPEG_RKMPP_ROOT}/include")
  set(FFMPEG_RKMPP_LIB   "${FFMPEG_RKMPP_ROOT}/lib")
  if(NOT FFMPEG_RKMPP_RPATH)
    set(FFMPEG_RKMPP_RPATH "${FFMPEG_RKMPP_LIB}")
  endif()
  if(EXISTS "${FFMPEG_RKMPP_INCLUDE}/libavcodec/avcodec.h")
    add_compile_definitions(USE_RTSP_MPP)
    include_directories(${FFMPEG_RKMPP_INCLUDE})
    link_directories(${FFMPEG_RKMPP_LIB})
    set(RTSP_MPP_SRCS src/rtsp_mpp_sender.cpp)
    set(RTSP_MPP_LIBS -lavformat -lavcodec -lavutil -lswscale -lswresample -lavdevice -lz -lpthread -llzma -lm rockchip_mpp)
    set(RTSP_MPP_BUILD_RPATH "${FFMPEG_RKMPP_RPATH}")
    message(STATUS "RTSP+MPP: using FFmpeg at ${FFMPEG_RKMPP_ROOT}")
  else()
    message(STATUS "FFMPEG_RKMPP_ROOT not found, RTSP+MPP disabled")
  endif()
endif()
if(NOT RTSP_MPP_SRCS)
  set(RTSP_MPP_SRCS "")
  set(RTSP_MPP_LIBS "")
  set(RTSP_MPP_BUILD_RPATH "")
endif()

# deepsort
add_subdirectory(deepsort)

# common include dirs
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}
    ${EIGEN3_INCLUDE_DIR}
)

# ---- rknn_yolov8_demo: YOLOv8 detection + DeepSort tracking ----
add_executable(rknn_yolov8_demo
        src/main.cc
        src/postprocess.cc
        src/rk_common.cc
        ${RTSP_MPP_SRCS}
)

target_link_libraries(rknn_yolov8_demo
  deepsort
  ${RKNN_RT_LIB}
  ${RGA_LIB}
  ${OpenCV_LIBS}
  ${RTSP_MPP_LIBS}
)

# ---- camera_rtsp_pusher: dual-camera raw RTSP pusher ----
add_executable(camera_rtsp_pusher
        src/camera_rtsp_pusher.cc
        ${RTSP_MPP_SRCS}
)

target_link_libraries(camera_rtsp_pusher
  ${RGA_LIB}
  ${OpenCV_LIBS}
  ${RTSP_MPP_LIBS}
)
if(RTSP_MPP_BUILD_RPATH)
  foreach(tgt rknn_yolov8_demo camera_rtsp_pusher)
    set_target_properties(${tgt} PROPERTIES
      BUILD_RPATH "$ORIGIN/lib;${RTSP_MPP_BUILD_RPATH}"
      INSTALL_RPATH "$ORIGIN/lib;${RTSP_MPP_BUILD_RPATH}"
    )
    target_link_options(${tgt} PRIVATE -Wl,--disable-new-dtags)
    add_custom_command(TARGET ${tgt} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${tgt}>/lib"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${FFMPEG_RKMPP_LIB}/libavformat.so.60"
        "${FFMPEG_RKMPP_LIB}/libavcodec.so.60"
        "${FFMPEG_RKMPP_LIB}/libavutil.so.58"
        "${FFMPEG_RKMPP_LIB}/libswscale.so.7"
        "${FFMPEG_RKMPP_LIB}/libswresample.so.4"
        "$<TARGET_FILE_DIR:${tgt}>/lib"
      VERBATIM
    )
  endforeach()
endif()

# ---- install ----
set(CMAKE_INSTALL_PREFIX ${CMAKE_SOURCE_DIR}/install/rknn_yolov8_demo_${CMAKE_SYSTEM_NAME})
install(TARGETS rknn_yolov8_demo camera_rtsp_pusher DESTINATION ./)
install(PROGRAMS ${RKNN_RT_LIB} DESTINATION lib)
install(PROGRAMS ${RGA_LIB} DESTINATION lib)
if(OpenCV_INSTALL_LIBS)
  install(PROGRAMS ${OpenCV_INSTALL_LIBS} DESTINATION lib)
endif()
install(DIRECTORY model DESTINATION ./)

# MediaMTX RTSP server (static binary)
install(PROGRAMS ${CMAKE_SOURCE_DIR}/mediamtx_bin/mediamtx DESTINATION ./mediamtx_bin)
install(FILES ${CMAKE_SOURCE_DIR}/mediamtx_bin/mediamtx.yml DESTINATION ./mediamtx_bin)
