/*
 * Copyright (c) 2021-2025, NVIDIA CORPORATION. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

__attribute__((constructor)) static void configure_cuda_context(void)
{
    // Spark's executor environment is inherited by Hadoop helper processes. Limit CUDA
    // initialization to the executor itself so the helpers can start without loading the driver.
    char executable[4096];
    ssize_t size = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    if (size < 0) return;
    executable[size] = '\0';
    const char *name = strrchr(executable, '/');
    if (!name || strcmp(name + 1, "java") != 0) return;

    void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver) {
        fprintf(stderr, "CUDA scheduler setup: cannot load libcuda: %s\n", dlerror());
        return;
    }
    CUresult (*init)(unsigned int) = dlsym(driver, "cuInit");
    CUresult (*count_devices)(int *) = dlsym(driver, "cuDeviceGetCount");
    CUresult (*get_device)(CUdevice *, int) = dlsym(driver, "cuDeviceGet");
    CUresult (*get_state)(CUdevice, unsigned int *, int *) =
        dlsym(driver, "cuDevicePrimaryCtxGetState");
    CUresult (*set_flags)(CUdevice, unsigned int) =
        dlsym(driver, "cuDevicePrimaryCtxSetFlags_v2");
    int count = 0;
    if (!init || !count_devices || !get_device || !get_state || !set_flags ||
        init(0) != CUDA_SUCCESS || count_devices(&count) != CUDA_SUCCESS) {
        fprintf(stderr, "CUDA scheduler setup: driver initialization failed\n");
        return;
    }
    for (int ordinal = 0; ordinal < count; ordinal++) {
        CUdevice device;
        unsigned int flags;
        int active;
        if (get_device(&device, ordinal) != CUDA_SUCCESS ||
            get_state(device, &flags, &active) != CUDA_SUCCESS || active) {
            fprintf(stderr, "CUDA scheduler setup: device %d is unavailable or already active\n",
                    ordinal);
            continue;
        }
        unsigned int blocking = (flags & ~CU_CTX_SCHED_MASK) | CU_CTX_SCHED_BLOCKING_SYNC;
        CUresult result = set_flags(device, blocking);
        fprintf(stderr, "CUDA scheduler setup: device %d blocking sync result=%d\n",
                ordinal, result);
    }
}
