// Narrow, headless Objective-C ABI. Model scheduling and checkpoint logic live in Zig.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
#import <os/proc.h>
#endif
#if !TARGET_OS_SIMULATOR && (defined(__MAC_26_0) || defined(__IPHONE_26_0))
#define FM_HAS_METAL4 1
#else
#define FM_HAS_METAL4 0
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach.h>
#include <mach/mach_time.h>

// Opt-in diagnostics only: FLINT_PROFILE=1. These timings/throughputs are NOT
// benchmarks. Auto selection prefers dispatch counters, then encoder-boundary
// counters (one encoder/dispatch, same command buffer), then command GPU times
// (one synchronous command/dispatch). FLINT_PROFILE_METHOD=dispatch|stage|command
// forces a method for diagnostics; unsupported forced counters fail cleanly.
enum { FM_PROFILE_SAMPLES = 2048 };
typedef enum { FMProfileDispatch, FMProfileStage, FMProfileCommand } FMProfileMethod;
typedef struct {
    id<MTLCounterSet> counter_set;
    NSMutableArray *sample_buffers;
    NSMutableArray *names;
    NSMutableDictionary *totals;
    mach_timebase_info_data_t timebase;
    FMProfileMethod method;
    // Retained only through the logical batch (fm_finish), including across the
    // synchronous per-dispatch commands in the last-resort timing mode.
    NSMutableArray *resident_resources;
    NSMutableDictionary *resident_usage;
    uint64_t invalid_dispatches, failed_dispatches, profiled_submissions;
    uint64_t initial_dispatches;
    double initial_gpu_seconds;
} FMProfile;

enum { FM_PIPELINE_CACHE_SIZE = 128 }; // Power of two; bounded open-addressed cache.
typedef struct {
    char *name;
    uint32_t hash;
    // Borrowed from pipelines, which owns every cached pipeline until fm_close.
    id<MTLComputePipelineState> pipeline;
} FMPipelineCacheEntry;

#include "replay_state.h"

#if FM_HAS_METAL4
enum {
    FM_M4_SLOTS = 4,
    FM_M4_PARAMS_SIZE = 1024u * 1024u,
    FM_M4_MAX_CTXS = 64,
};
#endif

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    NSMutableDictionary *pipelines;
    FMPipelineCacheEntry pipeline_cache[FM_PIPELINE_CACHE_SIZE];
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    id<MTLComputePipelineState> last_pipeline;
    void *last_buffers[8];
    size_t last_buffer_count;
    uint64_t submissions, dispatches, barriers;
    double gpu_seconds;
    int has_dispatch;
    char device_name[256];
    FMProfile *profile;
    FMReplay *replay;
    int is_apple10;
    int mpp_mode;
#if FM_HAS_METAL4
    void *m4;
#endif
} FMContext;
static _Thread_local char fm_error_text[2048];
static void fail(NSString *message) {
    snprintf(fm_error_text, sizeof(fm_error_text), "%s", message.UTF8String ?: "Metal failure");
}
const char *fm_error(void) { return fm_error_text; }
static void reset_encoder_bindings(FMContext *c) {
    c->last_pipeline = nil;
    c->last_buffer_count = 0;
}
static void end_encoder(FMContext *c) {
    if (c->encoder) {
        [c->encoder endEncoding];
        [c->encoder release];
        c->encoder = nil;
    }
    c->has_dispatch = 0;
    reset_encoder_bindings(c);
}
static id<MTLComputeCommandEncoder> encoder_for(FMContext *, id<MTLCounterSampleBuffer>, NSUInteger);
#include "replay_impl.inc"

#if FM_HAS_METAL4
typedef struct API_AVAILABLE(macos(26.0), ios(26.0)) FMM4SlotTag {
    id<MTL4CommandAllocator> allocator;
    id<MTL4CommandBuffer> cmd;
    id<MTLBuffer> params_buf;
    uint8_t *params_ptr;
    uint64_t params_gpu;
    size_t params_off;
    uint64_t pending_sig;
} FMM4Slot API_AVAILABLE(macos(26.0), ios(26.0));

typedef struct API_AVAILABLE(macos(26.0), ios(26.0)) FMM4StateTag {
    int spin;
    id<MTL4CommandQueue> queue;
    id<MTL4ArgumentTable> arg_table;
    id<MTLResidencySet> residency;
    int residency_dirty;
    id<MTLSharedEvent> event;
    uint64_t seq;
    uint64_t submitted_ever;
    FMM4Slot slots[FM_M4_SLOTS];
    int active_slot;
    size_t next_slot;
    id<MTL4ComputeCommandEncoder> encoder;
    MTLStages last_stage;
    int pending_slots[FM_M4_SLOTS];
    size_t pending_count;
    uint64_t last_addrs[9];
} FMM4State API_AVAILABLE(macos(26.0), ios(26.0));

static inline FMM4State *m4_state(const FMContext *c) API_AVAILABLE(macos(26.0), ios(26.0)) {
    return (FMM4State *)c->m4;
}

static FMContext *m4_active_ctxs[FM_M4_MAX_CTXS];

static void m4_register_ctx(FMContext *c) {
    for (size_t i = 0; i < FM_M4_MAX_CTXS; ++i) {
        if (!m4_active_ctxs[i]) { m4_active_ctxs[i] = c; return; }
    }
}

static void m4_unregister_ctx(FMContext *c) {
    for (size_t i = 0; i < FM_M4_MAX_CTXS; ++i) {
        if (m4_active_ctxs[i] == c) { m4_active_ctxs[i] = NULL; return; }
    }
}

static void m4_track_allocation(FMContext *c, id<MTLBuffer> b) {
    if (!b || !c->m4) return;
    if (@available(macOS 26.0, iOS 26.0, *)) {
        FMM4State *m = m4_state(c);
        [m->residency addAllocation:b];
        m->residency_dirty = 1;
    }
}

static void m4_wait_sig(FMContext *c, uint64_t sig) API_AVAILABLE(macos(26.0), ios(26.0)) {
    if (!sig) return;
    FMM4State *m = m4_state(c);
    if (m->spin) {
        while (m->event.signaledValue < sig) {}
    } else {
        while (m->event.signaledValue < sig) {
            [m->event waitUntilSignaledValue:sig timeoutMS:5000];
        }
    }
}

static void m4_destroy(FMContext *c) {
    if (!c->m4) return;
    m4_unregister_ctx(c);
    if (@available(macOS 26.0, iOS 26.0, *)) {
        FMM4State *m = m4_state(c);
        if (m->encoder) {
            [m->encoder endEncoding];
            [m->encoder release];
            m->encoder = nil;
        }
        if (m->active_slot >= 0) {
            [m->slots[m->active_slot].cmd endCommandBuffer];
            m->active_slot = -1;
        }
        if (m->seq > 0 && m->event) {
            m4_wait_sig(c, m->seq);
        }
        if (m->queue && m->residency) {
            [m->queue removeResidencySet:m->residency];
        }
        if (m->residency) {
            [m->residency removeAllAllocations];
            [m->residency commit];
            [m->residency endResidency];
            [m->residency release];
            m->residency = nil;
        }
        for (size_t i = 0; i < FM_M4_SLOTS; ++i) {
            FMM4Slot *s = &m->slots[i];
            [s->cmd release]; s->cmd = nil;
            [s->allocator release]; s->allocator = nil;
            [s->params_buf release]; s->params_buf = nil;
            s->params_ptr = NULL;
            s->params_gpu = 0;
            s->params_off = 0;
            s->pending_sig = 0;
        }
        [m->event release]; m->event = nil;
        [m->arg_table release]; m->arg_table = nil;
        [m->queue release]; m->queue = nil;
    }
    free(c->m4);
    c->m4 = NULL;
}

static int m4_init(FMContext *c, int spin) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
        FMM4State *m = calloc(1, sizeof(*m));
        if (!m) { fail(@"Out of memory allocating Metal 4 state"); return 0; }
        c->m4 = m;
        m->active_slot = -1;
        m->spin = spin;
        m->queue = [c->device newMTL4CommandQueue];
        if (!m->queue) {
            fail(@"Metal 4 command queue unsupported on this device");
            m4_destroy(c);
            return 0;
        }
        NSError *error = nil;
        MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
        atd.maxBufferBindCount = 9;
        atd.initializeBindings = YES;
        m->arg_table = [c->device newArgumentTableWithDescriptor:atd error:&error];
        [atd release];
        if (!m->arg_table) {
            fail(error.localizedDescription ?: @"Cannot create Metal 4 argument table");
            m4_destroy(c);
            return 0;
        }
        MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
        rsd.initialCapacity = 64;
        m->residency = [c->device newResidencySetWithDescriptor:rsd error:&error];
        [rsd release];
        if (!m->residency) {
            fail(error.localizedDescription ?: @"Cannot create Metal residency set");
            m4_destroy(c);
            return 0;
        }
        [m->residency requestResidency];
        [m->queue addResidencySet:m->residency];
        m->event = [c->device newSharedEvent];
        if (!m->event) {
            fail(@"Cannot create Metal 4 shared event");
            m4_destroy(c);
            return 0;
        }
        m4_register_ctx(c);
        return 1;
    }
    fail(@"Metal 4 requires macOS 26+ or iOS 26+");
    return 0;
}

static int m4_drain(FMContext *c, size_t keep) API_AVAILABLE(macos(26.0), ios(26.0)) {
    @autoreleasepool {
        FMM4State *m = m4_state(c);
        if (!m->pending_count) return 1;
        size_t done = 0;
        while (m->pending_count - done > keep) {
            int slot_idx = m->pending_slots[done++];
            FMM4Slot *s = &m->slots[slot_idx];
            m4_wait_sig(c, s->pending_sig);
            [s->allocator reset];
            s->pending_sig = 0;
            s->params_off = 0;
        }
        if (done > 0) {
            memmove(m->pending_slots, m->pending_slots + done,
                    (m->pending_count - done) * sizeof(int));
            m->pending_count -= done;
        }
        return 1;
    }
}

static int m4_commit(FMContext *c) API_AVAILABLE(macos(26.0), ios(26.0)) {
    @autoreleasepool {
        FMM4State *m = m4_state(c);
        if (m->active_slot < 0) return 1;
        if (m->encoder) {
            [m->encoder endEncoding];
            [m->encoder release];
            m->encoder = nil;
        }
        FMM4Slot *s = &m->slots[m->active_slot];
        [s->cmd endCommandBuffer];
        if (m->residency_dirty) {
            [m->residency commit];
            m->residency_dirty = 0;
        }
        id<MTL4CommandBuffer> cb = s->cmd;
        [m->queue commit:&cb count:1];
        uint64_t sig = ++m->seq;
        [m->queue signalEvent:m->event value:sig];
        s->pending_sig = sig;
        m->pending_slots[m->pending_count++] = m->active_slot;
        m->active_slot = -1;
        m->last_stage = 0;
        c->last_pipeline = nil;
        c->last_buffer_count = 0;
        memset(m->last_addrs, 0, sizeof(m->last_addrs));
        ++c->submissions;
        ++m->submitted_ever;
        return 1;
    }
}

static int m4_finish(FMContext *c) API_AVAILABLE(macos(26.0), ios(26.0)) {
    if (!m4_commit(c)) return 0;
    return m4_drain(c, 0);
}

static int m4_ensure_encoder(FMContext *c) API_AVAILABLE(macos(26.0), ios(26.0)) {
    FMM4State *m = m4_state(c);
    if (m->active_slot < 0) {
        @autoreleasepool {
            if (m->pending_count >= FM_M4_SLOTS - 1) {
                if (!m4_drain(c, FM_M4_SLOTS - 2)) return 0;
            }
            int idx = (int)(m->next_slot++ % FM_M4_SLOTS);
            FMM4Slot *s = &m->slots[idx];
            if (s->pending_sig) {
                m4_wait_sig(c, s->pending_sig);
                [s->allocator reset];
                s->pending_sig = 0;
                for (size_t i = 0; i < m->pending_count; ++i) {
                    if (m->pending_slots[i] == idx) {
                        memmove(m->pending_slots + i, m->pending_slots + i + 1,
                                (m->pending_count - i - 1) * sizeof(int));
                        --m->pending_count;
                        break;
                    }
                }
            }
            if (!s->allocator) {
                s->allocator = [c->device newCommandAllocator];
                s->cmd = [c->device newCommandBuffer];
                if (!s->allocator || !s->cmd) { fail(@"Cannot allocate Metal 4 command slot"); return 0; }
            }
            if (!s->params_buf) {
                s->params_buf = [c->device newBufferWithLength:FM_M4_PARAMS_SIZE options:MTLResourceStorageModeShared];
                if (!s->params_buf) { fail(@"Cannot allocate Metal 4 params ring"); return 0; }
                s->params_ptr = (uint8_t *)[s->params_buf contents];
                s->params_gpu = [s->params_buf gpuAddress];
                [m->residency addAllocation:s->params_buf];
                m->residency_dirty = 1;
            }
            s->params_off = 0;
            [s->cmd beginCommandBufferWithAllocator:s->allocator];
            m->active_slot = idx;
        }
    }
    if (!m->encoder) {
        @autoreleasepool {
            m->encoder = [[m->slots[m->active_slot].cmd computeCommandEncoder] retain];
            if (!m->encoder) { fail(@"Cannot create Metal 4 compute encoder"); return 0; }
            [m->encoder setArgumentTable:m->arg_table];
            c->last_pipeline = nil;
            c->last_buffer_count = 0;
            m->last_stage = 0;
            memset(m->last_addrs, 0, sizeof(m->last_addrs));
            if (m->submitted_ever > 0) {
                [m->encoder barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                                       beforeStages:(MTLStageDispatch | MTLStageBlit)
                                  visibilityOptions:MTL4VisibilityOptionDevice];
            }
        }
    }
    return 1;
}
#endif

static void profile_destroy(FMProfile *p) {
    if (!p) return;
    [p->counter_set release]; [p->sample_buffers release];
    [p->names release]; [p->totals release];
    [p->resident_resources release]; [p->resident_usage release]; free(p);
}

static int profile_add_buffer(FMContext *c) {
    @autoreleasepool {
        FMProfile *p = c->profile;
        MTLCounterSampleBufferDescriptor *d = [[MTLCounterSampleBufferDescriptor alloc] init];
        d.counterSet = p->counter_set;
        d.storageMode = MTLStorageModeShared;
        d.sampleCount = FM_PROFILE_SAMPLES;
        d.label = @"Flint per-dispatch timestamps";
        NSError *error = nil;
        id<MTLCounterSampleBuffer> b = [c->device newCounterSampleBufferWithDescriptor:d error:&error];
        [d release];
        if (!b) {
            fail(error.localizedDescription ?: @"FLINT_PROFILE: cannot allocate timestamp samples");
            return 0;
        }
        [p->sample_buffers addObject:b]; [b release];
        return 1;
    }
}

static int profile_open(FMContext *c) {
    const char *requested = getenv("FLINT_PROFILE_METHOD");
    int automatic = !requested || strcmp(requested, "auto") == 0;
    int force_dispatch = requested && strcmp(requested, "dispatch") == 0;
    int force_stage = requested && strcmp(requested, "stage") == 0;
    int force_command = requested && strcmp(requested, "command") == 0;
    if (!automatic && !force_dispatch && !force_stage && !force_command) {
        fail(@"FLINT_PROFILE_METHOD must be auto, dispatch, stage, or command");
        return 0;
    }
    BOOL dispatch_supported = NO, stage_supported = NO;
    id<MTLCounterSet> timestamp_set = nil;
    if (@available(macOS 11.0, iOS 14.0, *)) {
        dispatch_supported = [c->device supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary];
        stage_supported = [c->device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];
        for (id<MTLCounterSet> set in c->device.counterSets) {
            if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
            for (id<MTLCounter> counter in set.counters) {
                if ([counter.name isEqualToString:MTLCommonCounterTimestamp]) timestamp_set = set;
            }
        }
    }
    FMProfileMethod method = FMProfileCommand;
    if ((automatic || force_dispatch) && dispatch_supported && timestamp_set) method = FMProfileDispatch;
    else if ((automatic || force_stage) && stage_supported && timestamp_set) method = FMProfileStage;
    else if (force_dispatch || force_stage) {
        fail(@"FLINT_PROFILE: requested timestamp counter method is unsupported; use auto or command, or unset FLINT_PROFILE");
        return 0;
    }
    if (method == FMProfileCommand) {
        if (@available(macOS 10.15, iOS 13.0, *)) { /* GPUStartTime/GPUEndTime available. */ }
        else { fail(@"FLINT_PROFILE: no supported GPU timestamp method"); return 0; }
    }
    FMProfile *p = calloc(1, sizeof(*p));
    if (!p) { fail(@"FLINT_PROFILE: cannot allocate profiler"); return 0; }
    c->profile = p;
    p->method = method;
    p->initial_dispatches = c->dispatches;
    p->initial_gpu_seconds = c->gpu_seconds;
    p->counter_set = method == FMProfileCommand ? nil : [timestamp_set retain];
    p->sample_buffers = [[NSMutableArray alloc] init];
    p->names = [[NSMutableArray alloc] init];
    p->totals = [[NSMutableDictionary alloc] init];
    if (method != FMProfileDispatch) {
        p->resident_resources = [[NSMutableArray alloc] init];
        p->resident_usage = [[NSMutableDictionary alloc] init];
    }
    if (method != FMProfileCommand &&
        (mach_timebase_info(&p->timebase) != KERN_SUCCESS || !p->timebase.denom)) {
        fail(@"FLINT_PROFILE: cannot calibrate timestamp clock");
        return 0;
    }
    return method == FMProfileCommand || profile_add_buffer(c);
}

static void profile_record(FMProfile *p, NSString *name, double us) {
    NSMutableDictionary *row = p->totals[name];
    if (!row) {
        row = [NSMutableDictionary dictionaryWithDictionary:@{
            @"kernel": name, @"count": @0, @"total_us": @0.0,
            @"min_us": @(us), @"max_us": @(us)
        }];
        p->totals[name] = row;
    }
    row[@"count"] = @([row[@"count"] unsignedLongLongValue] + 1);
    row[@"total_us"] = @([row[@"total_us"] doubleValue] + us);
    row[@"min_us"] = @(MIN([row[@"min_us"] doubleValue], us));
    row[@"max_us"] = @(MAX([row[@"max_us"] doubleValue], us));
}

static void profile_resolve(FMContext *c, int ok, double ns_per_tick) {
    FMProfile *p = c->profile;
    NSUInteger count = p->names.count;
    if (!ok) { p->failed_dispatches += count; [p->names removeAllObjects]; return; }
    ++p->profiled_submissions;
    for (NSUInteger base = 0; base < count; base += FM_PROFILE_SAMPLES / 2) {
        NSUInteger n = MIN(count - base, FM_PROFILE_SAMPLES / 2);
        id<MTLCounterSampleBuffer> b = p->sample_buffers[base / (FM_PROFILE_SAMPLES / 2)];
        // Shared counter samples are CPU-resolved only after command completion.
        NSData *data = [b resolveCounterRange:NSMakeRange(0, n * 2)];
        if (!(ns_per_tick > 0) || data.length != n * 2 * sizeof(MTLCounterResultTimestamp)) {
            p->invalid_dispatches += n;
            continue;
        }
        const MTLCounterResultTimestamp *samples = data.bytes;
        for (NSUInteger i = 0; i < n; ++i) {
            uint64_t begin = samples[i * 2].timestamp, end = samples[i * 2 + 1].timestamp;
            if (begin == MTLCounterErrorValue || end == MTLCounterErrorValue || end < begin) {
                ++p->invalid_dispatches;
                continue;
            }
            double us = (double)(end - begin) * ns_per_tick / 1000.0;
            profile_record(p, p->names[base + i], us);
        }
    }
    [p->names removeAllObjects];
}

static void profile_report(FMContext *c) {
    FMProfile *p = c->profile;
    NSArray *rows = [[p->totals allValues] sortedArrayUsingDescriptors:@[
        [NSSortDescriptor sortDescriptorWithKey:@"total_us" ascending:NO],
        [NSSortDescriptor sortDescriptorWithKey:@"kernel" ascending:YES]
    ]];
    uint64_t count = 0;
    double total_us = 0;
    for (NSMutableDictionary *row in rows) {
        uint64_t n = [row[@"count"] unsignedLongLongValue];
        row[@"mean_us"] = @([row[@"total_us"] doubleValue] / n);
        count += n;
        total_us += [row[@"total_us"] doubleValue];
    }
    NSDictionary *report = @{
        @"type": @"flint_kernel_profile", @"version": @1,
        @"profiling_overhead": @YES, @"benchmark": @NO,
        @"timestamp_method": p->method == FMProfileDispatch ? @"dispatch_boundary_counters" :
            (p->method == FMProfileStage ? @"encoder_boundary_counters" : @"command_gpu_start_end"),
        @"timestamp_barriers_per_dispatch": @(p->method == FMProfileDispatch ? 2 : 0),
        @"encoder_splitting": @(p->method != FMProfileDispatch),
        @"command_buffer_splitting": @(p->method == FMProfileCommand),
        @"cpu_wait_per_dispatch": @(p->method == FMProfileCommand),
        @"timing_scope": p->method == FMProfileDispatch ? @"dispatch plus sampling barriers" :
            (p->method == FMProfileStage ? @"whole compute encoder, including residency and bindings" :
             @"whole command buffer; synchronous CPU submission/wait overhead perturbs execution"),
        @"clock": p->method == FMProfileCommand ? @"Metal command GPUStartTime/GPUEndTime seconds" :
            @"GPU ticks calibrated against CPU nanosecond timestamps per submission",
        @"profiled_submissions": @(p->profiled_submissions),
        @"dispatches": @(count), @"total_us": @(total_us),
        @"encoded_dispatches": @(c->dispatches - p->initial_dispatches),
        @"command_gpu_us": @((c->gpu_seconds - p->initial_gpu_seconds) * 1000000.0),
        @"invalid_dispatches": @(p->invalid_dispatches),
        @"failed_dispatches": @(p->failed_dispatches), @"kernels": rows
    };
    NSError *error = nil;
    NSData *json = [NSJSONSerialization dataWithJSONObject:report options:0 error:&error];
    if (json) { fwrite(json.bytes, 1, json.length, stderr); fputc('\n', stderr); }
    else fprintf(stderr, "FLINT_PROFILE: could not serialize timestamp report\n");
}

int fm_is_m3_ultra(void *context) {
    FMContext *c = context;
    return c && strcmp(c->device_name, "Apple M3 Ultra") == 0;
}

const char *fm_device_name(void *context) {
    FMContext *c = context;
    return (c && c->device_name[0]) ? c->device_name : "unknown";
}

static id<MTLLibrary> build_metal_library(id<MTLDevice> device, const char *source,
                                        const char *extra_source, int fast_math,
                                        int want_msl4, int want_msl41, NSError **error) {
    MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
    // Precise arithmetic makes the baseline easier to compare with a reference.
    if (@available(macOS 15.0, iOS 18.0, *)) {
        options.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
        if (options.languageVersion < MTLLanguageVersion3_2)
            options.languageVersion = MTLLanguageVersion3_2;
    } else if (fast_math) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = YES;
#pragma clang diagnostic pop
    }
    if (want_msl4) {
#if defined(__MAC_27_0) || defined(__IPHONE_27_0)
        if (want_msl41) {
            if (@available(macOS 27.0, iOS 27.0, *)) {
                options.languageVersion = MTLLanguageVersion4_1;
            }
        } else
#endif
        {
#if defined(__MAC_26_0) || defined(__IPHONE_26_0)
            if (@available(macOS 26.0, iOS 26.0, *)) {
                options.languageVersion = MTLLanguageVersion4_0;
            }
#else
            (void)want_msl41;
#endif
        }
    } else {
        (void)want_msl41;
    }
    NSString *src_str = (extra_source && extra_source[0])
        ? [NSString stringWithFormat:@"%s\n%s", source, extra_source]
        : [NSString stringWithUTF8String:source];
    id<MTLLibrary> lib = [device newLibraryWithSource:src_str options:options error:error];
    [options release];
    return lib;
}

static uint64_t fm_effective_mem_budget(id<MTLDevice> device) {
    uint64_t wss = device ? (uint64_t)[device recommendedMaxWorkingSetSize] : 0;
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
    size_t proc_avail = os_proc_available_memory();
    if (proc_avail > 0 && (wss == 0 || (uint64_t)proc_avail < wss)) {
        return (uint64_t)proc_avail;
    }
#endif
    return wss;
}

static void *fm_open_impl(const char *source, int fast_math, const char *extra_source, int allow_auto) {
    FMContext *c = calloc(1, sizeof(*c));
    if (!c) return NULL;
    FMContext *res = NULL;
    @autoreleasepool {
        c->device = MTLCreateSystemDefaultDevice();
        if (!c->device
#if !TARGET_OS_SIMULATOR
            || !c->device.hasUnifiedMemory
#endif
        ) {
            fail(@"A unified-memory Apple GPU is required");
            goto bad;
        }
        snprintf(c->device_name, sizeof(c->device_name), "%s", c->device.name.UTF8String ?: "unknown");
        const char *profile = getenv("FLINT_PROFILE");
        int profile_enabled = (profile && strcmp(profile, "1") == 0);
        const char *m4_env = getenv("NANO_METAL4");
        const char *mpp_env = getenv("NANO_MPP");
        if (!mpp_env) mpp_env = getenv("NANO_COHERE_MPP");

        int is_apple10 = 0;
        int is_apple9_plus = 0;
        int supports_metal4 = 0;
#if FM_HAS_METAL4
        if (@available(macOS 26.0, iOS 26.0, *)) {
            // MTLGPUFamilyApple9 = 1009, MTLGPUFamilyApple10 = 1010, MTLGPUFamilyMetal4 = 5002.
            is_apple9_plus = [c->device supportsFamily:(MTLGPUFamily)1009] ? 1 : 0;
            is_apple10 = [c->device supportsFamily:(MTLGPUFamily)1010] ? 1 : 0;
            supports_metal4 = [c->device supportsFamily:(MTLGPUFamily)5002] ? 1 : 0;
        }
#endif
        c->is_apple10 = is_apple10;
        uint64_t wss = fm_effective_mem_budget(c->device);
#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
        int has_m4_mem = (wss >= (uint64_t)1536u * 1024u * 1024u);
#else
        int has_m4_mem = (wss >= (uint64_t)6 * 1024u * 1024u * 1024u);
#endif

        int m4_forced_off = (m4_env && strcmp(m4_env, "0") == 0);
        int m4_is_auto = (!m4_env || !m4_env[0] || strcmp(m4_env, "auto") == 0);
        int want_msl4_no_mpp = (m4_env && (strcmp(m4_env, "msl4") == 0 || strcmp(m4_env, "msl41") == 0 ||
                                           strcmp(m4_env, "1") == 0 || strcmp(m4_env, "spin") == 0));
        int want_msl41 = (m4_env && strcmp(m4_env, "msl41") == 0);
        int m4_explicit = (m4_env && (strcmp(m4_env, "1") == 0 || strcmp(m4_env, "spin") == 0));
        int m4_auto = (allow_auto && m4_is_auto && FM_HAS_METAL4 && is_apple10 && supports_metal4 && has_m4_mem);
        int want_m4_runtime = (m4_explicit || m4_auto) && FM_HAS_METAL4 && !profile_enabled;
        int want_m4_spin = (m4_env && strcmp(m4_env, "spin") == 0) || m4_auto;

        int has_extra = (extra_source && extra_source[0] != '\0');
        int mpp_forced = 0;
        int mpp_mode = 0;
        if (has_extra) {
            if (mpp_env && strcmp(mpp_env, "0") == 0) {
                mpp_mode = 0;
            } else if (mpp_env && strcmp(mpp_env, "1") == 0) {
                mpp_mode = 1;
                mpp_forced = 1;
            } else if (mpp_env && strcmp(mpp_env, "auto") == 0) {
                if (FM_HAS_METAL4 && supports_metal4 && is_apple9_plus && !profile_enabled) {
                    mpp_mode = is_apple10 ? 1 : 2;
                }
            } else if (allow_auto && !m4_forced_off && FM_HAS_METAL4 && is_apple10 && supports_metal4 && has_m4_mem && !profile_enabled) {
                mpp_mode = 1;
            }
        }
        int want_msl4 = want_msl4_no_mpp || want_m4_runtime || (mpp_mode > 0);

        NSError *error = nil;
        c->library = build_metal_library(c->device, source, mpp_mode > 0 ? extra_source : NULL,
                                         fast_math, want_msl4, want_msl41, &error);
        if (!c->library && mpp_mode > 0 && !mpp_forced) {
            // Fall back gracefully to Metal 3 kernels if MPP fails to compile on this GPU/OS.
            error = nil;
            mpp_mode = 0;
            want_msl4 = want_msl4_no_mpp || want_m4_runtime;
            c->library = build_metal_library(c->device, source, NULL, fast_math, want_msl4, want_msl41, &error);
        }
        if (!c->library) {
            fail(error.localizedDescription ?: @"Cannot create Metal library");
            goto bad;
        }
        c->mpp_mode = mpp_mode;
        if (profile_enabled && !profile_open(c)) goto bad;
        c->pipelines = [[NSMutableDictionary alloc] init];
#if FM_HAS_METAL4
        if (want_m4_runtime) {
            if (!m4_init(c, want_m4_spin)) {
                if (!m4_explicit) {
                    fm_error_text[0] = '\0';
                    want_m4_runtime = 0;
                } else {
                    goto bad;
                }
            }
        }
#else
        (void)want_m4_spin;
        (void)m4_explicit;
#endif
        if (!want_m4_runtime) {
            c->queue = [c->device newCommandQueue];
            if (!c->queue) {
                fail(@"Cannot create Metal queue");
                goto bad;
            }
        }
        (void)is_apple9_plus;
        (void)supports_metal4;
        (void)has_m4_mem;
        (void)m4_forced_off;
        (void)m4_is_auto;
        res = c;
        goto done;
    bad:
        profile_destroy(c->profile);
        [c->pipelines release]; [c->library release]; [c->queue release]; [c->device release];
        free(c);
    done:;
    }
    return res;
}

void *fm_open(const char *source) {
    return fm_open_impl(source, 0, NULL, 0);
}

void *fm_open_fast(const char *source) {
    return fm_open_impl(source, 1, NULL, 0);
}

void *fm_open_fast_extra(const char *source, const char *extra_source) {
    return fm_open_impl(source, 1, extra_source, 0);
}

void *fm_open_hybrid(const char *source, const char *extra_source) {
    return fm_open_impl(source, 0, extra_source, 1);
}

void *fm_open_fast_hybrid(const char *source, const char *extra_source) {
    return fm_open_impl(source, 1, extra_source, 1);
}

static id<MTLComputeCommandEncoder> encoder_for(FMContext *c,
        id<MTLCounterSampleBuffer> samples, NSUInteger sample_index) {
    if (!c->command || !c->encoder) {
        @autoreleasepool {
            if (!c->command) c->command = [[c->queue commandBuffer] retain];
            if (!c->encoder) {
                if (c->profile && c->profile->method == FMProfileStage) {
                    if (@available(macOS 11.0, iOS 14.0, *)) {
                        MTLComputePassDescriptor *d = [MTLComputePassDescriptor computePassDescriptor];
                        d.dispatchType = MTLDispatchTypeSerial;
                        MTLComputePassSampleBufferAttachmentDescriptor *a = d.sampleBufferAttachments[0];
                        a.sampleBuffer = samples;
                        a.startOfEncoderSampleIndex = sample_index;
                        a.endOfEncoderSampleIndex = sample_index + 1;
                        c->encoder = [[c->command computeCommandEncoderWithDescriptor:d] retain];
                    }
                } else if (c->replay && c->replay->active)
                    c->encoder = [[c->command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] retain];
                else c->encoder = [[c->command computeCommandEncoder] retain];
                reset_encoder_bindings(c);
                // GPU-address resources are not implicitly tracked by direct bindings.
                // Every split encoder needs the entire logical batch's declarations.
                if (c->profile) {
                    for (id<MTLResource> resource in c->profile->resident_resources) {
                        NSValue *key = [NSValue valueWithPointer:resource];
                        MTLResourceUsage usage = [c->profile->resident_usage[key] unsignedIntegerValue];
                        [c->encoder useResource:resource usage:usage];
                    }
                }
            }
            if (!c->encoder) fail(@"Cannot create compute encoder");
        }
    }
    return c->encoder;
}
static int resident(FMContext *c, id<MTLBuffer> buffer, MTLResourceUsage usage) {
    if (!c || !buffer) { fail(@"Cannot declare a nil resident resource"); return 0; }
#if FM_HAS_METAL4
    if (c->m4) return 1;
#endif
    if (c->replay) {
        NSValue *key = [NSValue valueWithPointer:buffer];
        if (usage & MTLResourceUsageWrite) [c->replay->read_only removeObject:key];
        else [c->replay->read_only addObject:key];
    }
    if (c->profile && c->profile->method != FMProfileDispatch) {
        if (!buffer) { fail(@"Cannot declare a nil resident resource"); return 0; }
        NSValue *key = [NSValue valueWithPointer:buffer];
        NSNumber *previous = c->profile->resident_usage[key];
        if (!previous) [c->profile->resident_resources addObject:buffer];
        usage |= previous.unsignedIntegerValue;
        c->profile->resident_usage[key] = @(usage);
        // Residency calls do not create an empty sampled encoder. Dispatch will
        // declare the union of read/write usage on its newly created encoder.
        if (c->encoder) [c->encoder useResource:buffer usage:usage];
        return 1;
    }
    id<MTLComputeCommandEncoder> encoder = encoder_for(c, nil, 0);
    if (!encoder) return 0;
    [encoder useResource:buffer usage:usage];
    return 1;
}
uint64_t fm_address(void *buffer) { return [(id<MTLBuffer>)buffer gpuAddress]; }
int fm_resident(void *opaque, void *buffer) {
    FMContext *c = opaque;
    @autoreleasepool {
        return resident(c, (id<MTLBuffer>)buffer, MTLResourceUsageRead);
    }
}
int fm_resident_write(void *opaque, void *buffer) {
    FMContext *c = opaque;
    @autoreleasepool {
        return resident(c, (id<MTLBuffer>)buffer, MTLResourceUsageRead | MTLResourceUsageWrite);
    }
}
typedef struct { uint64_t submissions, dispatches, barriers; double gpu_seconds; } FMStats;
void fm_stats(void *opaque, FMStats *out) {
    FMContext *c = opaque;
    *out = (FMStats){c->submissions, c->dispatches, c->barriers, c->gpu_seconds};
}

static int submit_command(FMContext *c) {
    if (!c->command) return 1;
    @autoreleasepool {
        end_encoder(c);
        ++c->submissions;
        MTLTimestamp cpu_begin = 0, gpu_begin = 0;
        if (c->profile && c->profile->method != FMProfileCommand)
            [c->device sampleTimestamps:&cpu_begin gpuTimestamp:&gpu_begin];
        [c->command commit];
        [c->command waitUntilCompleted];
        int ok = c->command.status == MTLCommandBufferStatusCompleted;
        if (!ok) fail(c->command.error.localizedDescription ?: @"Metal command failed");
        double begin = c->command.GPUStartTime, end = c->command.GPUEndTime;
        if (ok && end >= begin) c->gpu_seconds += end - begin;
        if (c->profile && c->profile->method == FMProfileCommand) {
            FMProfile *p = c->profile;
            if (!ok) p->failed_dispatches += p->names.count;
            else {
                ++p->profiled_submissions;
                if (p->names.count == 1 && begin > 0 && end >= begin)
                    profile_record(p, p->names[0], (end - begin) * 1000000.0);
                else p->invalid_dispatches += p->names.count;
            }
            [p->names removeAllObjects];
        } else if (c->profile) {
            MTLTimestamp cpu_end = 0, gpu_end = 0;
            [c->device sampleTimestamps:&cpu_end gpuTimestamp:&gpu_end];
            // sampleTimestamps returns CPU nanoseconds, not raw mach absolute ticks.
            // Calibrate GPU counter ticks against that clock once per batch.
            double ns_per_tick = 0;
            if (cpu_end > cpu_begin && gpu_end > gpu_begin)
                ns_per_tick = (double)(cpu_end - cpu_begin) / (double)(gpu_end - gpu_begin);
            profile_resolve(c, ok, ns_per_tick);
        }
        [c->command release]; c->command = nil;
        return ok;
    }
}
int fm_profile_begin(void *opaque) {
    FMContext *c = opaque;
    @autoreleasepool {
        if (c->profile || c->command || c->encoder || (c->replay && c->replay->active)) {
            fail(@"Profiling requires an idle, unprofiled non-replay context");
            return 0;
        }
        return profile_open(c);
    }
}
int fm_finish(void *opaque) {
    FMContext *c = opaque;
    @autoreleasepool {
#if FM_HAS_METAL4
        if (c->m4) {
            if (@available(macOS 26.0, iOS 26.0, *)) {
                return m4_finish(c);
            }
        }
#endif
        if (!replay_encode(c)) return 0;
        int ok = submit_command(c);
        // End of the logical command/batch: do not retain no-copy mmap buffers into
        // the next model. Command fallback keeps these only between its dispatches.
        if (c->profile) {
            [c->profile->resident_resources removeAllObjects];
            [c->profile->resident_usage removeAllObjects];
        }
        return ok;
    }
}
static void fm_d2_cleanup_owner(void *opaque);

void fm_close(void *opaque) {
    FMContext *c = opaque;
    if (!c) return;
    @autoreleasepool {
        fm_finish(c);
#if FM_HAS_METAL4
        m4_destroy(c);
#endif
        replay_destroy(c->replay);
        if (c->profile) { profile_report(c); profile_destroy(c->profile); }
        fm_d2_cleanup_owner(opaque);
        for (size_t i = 0; i < FM_PIPELINE_CACHE_SIZE; ++i) free(c->pipeline_cache[i].name);
        [c->pipelines release]; [c->library release];
        [c->queue release]; [c->device release];
        free(c);
    }
}
void *fm_alloc(void *opaque, size_t length) {
    FMContext *c = opaque;
    @autoreleasepool {
        size_t alloc_len = ((MAX(length, (size_t)4) + 15u) & ~(size_t)15u) + 16u;
        id<MTLBuffer> b = [c->device newBufferWithLength:alloc_len options:MTLResourceStorageModeShared];
        if (!b) fail(@"Metal buffer allocation failed (size or memory limit)");
#if FM_HAS_METAL4
        m4_track_allocation(c, b);
#endif
        return b;
    }
}
void *fm_alloc_private(void *opaque, size_t length) {
    FMContext *c = opaque;
    @autoreleasepool {
        size_t alloc_len = ((MAX(length, (size_t)4) + 15u) & ~(size_t)15u) + 16u;
        id<MTLBuffer> b = [c->device newBufferWithLength:alloc_len options:MTLResourceStorageModePrivate];
        if (!b) fail(@"Metal private buffer allocation failed (size or memory limit)");
#if FM_HAS_METAL4
        m4_track_allocation(c, b);
#endif
        return b;
    }
}
void *fm_wrap(void *opaque, void *bytes, size_t length) {
    FMContext *c = opaque;
    @autoreleasepool {
        id<MTLBuffer> b = [c->device newBufferWithBytesNoCopy:bytes length:length
                                                   options:MTLResourceStorageModeShared deallocator:nil];
        if (!b) fail(@"Cannot wrap checkpoint mapping in a Metal buffer");
#if FM_HAS_METAL4
        m4_track_allocation(c, b);
#endif
        return b;
    }
}
void *fm_contents(void *buffer) { return [(id<MTLBuffer>)buffer contents]; }
void fm_release(void *buffer) {
    if (!buffer) return;
    @autoreleasepool {
        id<MTLBuffer> b = (id<MTLBuffer>)buffer;
#if FM_HAS_METAL4
        if (@available(macOS 26.0, iOS 26.0, *)) {
            for (size_t i = 0; i < FM_M4_MAX_CTXS; ++i) {
                FMContext *c = m4_active_ctxs[i];
                if (c && c->m4) {
                    FMM4State *m = m4_state(c);
                    if (m->residency && [m->residency containsAllocation:b]) {
                        [m->residency removeAllocation:b];
                        m->residency_dirty = 1;
                    }
                }
            }
        }
#endif
        [b release];
    }
}

enum { FM_D2_BARRIER = 1, FM_D2_CONCURRENT = 2, FM_D2_NO_BARRIER = 4, FM_D2_PENDING = 64 };

static id<MTLComputePipelineState> lookup_pipeline(FMContext *c, const char *name) {
    uint32_t hash = 2166136261u;
    for (const unsigned char *p = (const unsigned char *)name; *p; ++p)
        hash = (hash ^ *p) * 16777619u;
    FMPipelineCacheEntry *entry = NULL;
    id<MTLComputePipelineState> pipeline = nil;
    for (size_t i = 0; i < FM_PIPELINE_CACHE_SIZE; ++i) {
        FMPipelineCacheEntry *candidate = &c->pipeline_cache[(hash + i) & (FM_PIPELINE_CACHE_SIZE - 1)];
        if (!candidate->name) { entry = candidate; break; }
        if (candidate->hash == hash && strcmp(candidate->name, name) == 0) {
            pipeline = candidate->pipeline;
            break;
        }
    }
    if (!pipeline) {
        @autoreleasepool {
            NSString *key = [NSString stringWithUTF8String:name];
            pipeline = c->pipelines[key];
            if (!pipeline) {
                id<MTLFunction> f = [c->library newFunctionWithName:key];
                if (!f) { fail([@"Missing Metal kernel: " stringByAppendingString:key]); return nil; }
                NSError *error = nil;
                if (c->replay) {
                    MTLComputePipelineDescriptor *d = [[MTLComputePipelineDescriptor alloc] init];
                    d.computeFunction = f;
                    d.supportIndirectCommandBuffers = YES;
                    pipeline = [c->device newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
                    [d release];
                } else pipeline = [c->device newComputePipelineStateWithFunction:f error:&error];
                [f release];
                if (!pipeline) { fail(error.localizedDescription); return nil; }
                c->pipelines[key] = pipeline;
                [pipeline release];
            }
            // Caller names may be temporary. Full cache/allocation failure simply
            // falls back to the owning dictionary without changing dispatch errors.
            if (entry && (entry->name = strdup(name))) {
                entry->hash = hash;
                entry->pipeline = pipeline;
            }
        }
    }
    return pipeline;
}

#if FM_HAS_METAL4
static int m4_dispatch_common(FMContext *c, const char *name, void *const *buffers, size_t count,
                              const void *params, size_t param_size, size_t threads, size_t group,
                              void *indirect_buf, size_t indirect_off, int flags) API_AVAILABLE(macos(26.0), ios(26.0)) {
    if (count > 8) { fail(@"Too many Metal buffers"); return 0; }
    if (!indirect_buf && threads == 0) return 1;
    id<MTLComputePipelineState> pipeline = lookup_pipeline(c, name);
    if (!pipeline) return 0;
    if (group > pipeline.maxTotalThreadsPerThreadgroup) { fail(@"Invalid threadgroup size"); return 0; }
    if (!m4_ensure_encoder(c)) return 0;
    size_t aligned = (param_size > 0) ? ((param_size + 255u) & ~(size_t)255u) : 0;
    if (aligned > FM_M4_PARAMS_SIZE) { fail(@"Metal 4 parameter size exceeds ring"); return 0; }
    FMM4State *m = m4_state(c);
    FMM4Slot *s = &m->slots[m->active_slot];
    if (s->params_off + aligned > FM_M4_PARAMS_SIZE) {
        if (!m4_commit(c) || !m4_ensure_encoder(c)) return 0;
        s = &m->slots[m->active_slot];
    }
    if (m->last_stage & MTLStageBlit) {
        [m->encoder barrierAfterEncoderStages:MTLStageBlit
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
        m->last_stage &= ~MTLStageBlit;
        ++c->barriers;
    }
    if ((m->last_stage & MTLStageDispatch) && !(flags & FM_D2_NO_BARRIER)) {
        [m->encoder barrierAfterEncoderStages:MTLStageDispatch
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
        ++c->barriers;
    }
    if (pipeline != c->last_pipeline) {
        [m->encoder setComputePipelineState:pipeline];
        c->last_pipeline = pipeline;
    }
    for (size_t i = 0; i < count; ++i) {
        uint64_t addr = [(id<MTLBuffer>)buffers[i] gpuAddress];
        if (i >= c->last_buffer_count || addr != m->last_addrs[i]) {
            [m->arg_table setAddress:addr atIndex:i];
            m->last_addrs[i] = addr;
        }
    }
    if (count > c->last_buffer_count) c->last_buffer_count = count;
    if (aligned > 0) {
        memcpy(s->params_ptr + s->params_off, params, param_size);
        [m->arg_table setAddress:(s->params_gpu + s->params_off) atIndex:8];
        s->params_off += aligned;
    }
    if (indirect_buf) {
        uint64_t ib_addr = [(id<MTLBuffer>)indirect_buf gpuAddress] + (uint64_t)indirect_off;
        [m->encoder dispatchThreadgroupsWithIndirectBuffer:ib_addr
                                    threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    } else {
        [m->encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    }
    m->last_stage |= MTLStageDispatch;
    ++c->dispatches;
    return 1;
}

static int m4_blit_copy(FMContext *c, void *src, size_t src_off, void *dst, size_t dst_off, size_t size) API_AVAILABLE(macos(26.0), ios(26.0)) {
    if (!m4_ensure_encoder(c)) return 0;
    FMM4State *m = m4_state(c);
    if (m->last_stage & MTLStageDispatch) {
        [m->encoder barrierAfterEncoderStages:MTLStageDispatch
                          beforeEncoderStages:MTLStageBlit
                            visibilityOptions:MTL4VisibilityOptionDevice];
        m->last_stage &= ~MTLStageDispatch;
        ++c->barriers;
    }
    [m->encoder copyFromBuffer:(id<MTLBuffer>)src sourceOffset:src_off
                      toBuffer:(id<MTLBuffer>)dst destinationOffset:dst_off size:size];
    m->last_stage |= MTLStageBlit;
    return 1;
}
#endif

static int dispatch_common_impl(void *opaque, const char *name, void *const *buffers, size_t count,
                                const void *params, size_t param_size, size_t threads, size_t group,
                                void *indirect_buf, size_t indirect_off) {
    FMContext *c = opaque;
#if FM_HAS_METAL4
    if (c->m4 && !c->profile && !c->replay) {
        if (@available(macOS 26.0, iOS 26.0, *)) {
            return m4_dispatch_common(c, name, buffers, count, params, param_size, threads, group, indirect_buf, indirect_off, 0);
        }
    }
#endif
    id<MTLComputePipelineState> pipeline = lookup_pipeline(c, name);
    if (!pipeline) return 0;
    if (group > pipeline.maxTotalThreadsPerThreadgroup) { fail(@"Invalid threadgroup size"); return 0; }
    if (c->replay && c->replay->active) {
        if (indirect_buf) { fail(@"Indirect dispatch unsupported in replay"); return 0; }
        @autoreleasepool {
            return replay_record(c, pipeline, buffers, count, params, param_size, threads, group);
        }
    }
    id<MTLCounterSampleBuffer> samples = nil;
    NSUInteger sample_index = 0;
    if (c->profile && c->profile->method != FMProfileCommand) {
        NSUInteger dispatch_index = c->profile->names.count;
        NSUInteger buffer_index = dispatch_index / (FM_PROFILE_SAMPLES / 2);
        if (buffer_index == c->profile->sample_buffers.count && !profile_add_buffer(c)) return 0;
        samples = c->profile->sample_buffers[buffer_index];
        sample_index = (dispatch_index % (FM_PROFILE_SAMPLES / 2)) * 2;
    }
    id<MTLComputeCommandEncoder> encoder = encoder_for(c, samples, sample_index);
    if (!encoder) return 0;
    if (c->profile) {
        @autoreleasepool {
            [c->profile->names addObject:[NSString stringWithUTF8String:name]];
        }
    }
    if (count > 8) { fail(@"Too many Metal buffers"); return 0; }
    // Explicit buffer hazards preserve inter-dispatch dependencies within one encoder.
    if (c->has_dispatch) { [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]; ++c->barriers; }
    if (pipeline != c->last_pipeline) {
        [encoder setComputePipelineState:pipeline];
        c->last_pipeline = pipeline;
    }
    for (size_t i = 0; i < count; ++i) {
        if (i >= c->last_buffer_count || buffers[i] != c->last_buffers[i]) {
            [encoder setBuffer:(id<MTLBuffer>)buffers[i] offset:0 atIndex:i];
            c->last_buffers[i] = buffers[i];
        }
    }
    if (count > c->last_buffer_count) c->last_buffer_count = count;
    [encoder setBytes:params length:param_size atIndex:8];
    if (samples && c->profile->method == FMProfileDispatch)
        [encoder sampleCountersInBuffer:samples atSampleIndex:sample_index withBarrier:YES];
    if (indirect_buf) {
        [encoder dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirect_buf
                                  indirectBufferOffset:indirect_off
                                 threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    } else {
        [encoder dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    }
    if (samples && c->profile->method == FMProfileDispatch)
        [encoder sampleCountersInBuffer:samples atSampleIndex:sample_index + 1 withBarrier:YES];
    c->has_dispatch = 1;
    ++c->dispatches;
    if (c->profile && c->profile->method != FMProfileDispatch) {
        end_encoder(c);
        // Serial encoders on one command buffer preserve buffer hazards between
        // dispatches; command fallback additionally waits after every dispatch.
        if (c->profile->method == FMProfileCommand) {
            int ok = submit_command(c);
            if (!ok) {
                [c->profile->resident_resources removeAllObjects];
                [c->profile->resident_usage removeAllObjects];
            }
            return ok;
        }
    }
    return 1;
}

static int dispatch_impl(void *opaque, const char *name, void *const *buffers, size_t count,
                         const void *params, size_t param_size, size_t threads, size_t group) {
    return dispatch_common_impl(opaque, name, buffers, count, params, param_size, threads, group, NULL, 0);
}

int fm_dispatch(void *opaque, const char *name, void *const *buffers, size_t count,
                const void *params, size_t param_size, size_t threads, size_t group) {
    int ok = dispatch_impl(opaque, name, buffers, count, params, param_size, threads, group);
    FMContext *c = opaque;
    if (!ok && c->replay && c->replay->active) {
        // No ICB dispatch executes until finish. Never submit a partial frame.
        c->replay->cursor = 0;
        c->has_dispatch = 0;
    }
    return ok;
}

int fm_dispatch_indirect(void *opaque, const char *name, void *const *buffers, size_t count,
                         const void *params, size_t param_size,
                         void *indirect_buf, size_t indirect_off, size_t group) {
    return dispatch_common_impl(opaque, name, buffers, count, params, param_size, 0, group, indirect_buf, indirect_off);
}

void *fm_map(const char *path, size_t *length, size_t *mapped_length) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { snprintf(fm_error_text, sizeof(fm_error_text), "Cannot open checkpoint file"); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }
    size_t page = (size_t)getpagesize();
    *length = (size_t)st.st_size;
    if (*length > SIZE_MAX - page + 1) { close(fd); return NULL; }
    *mapped_length = (*length + page - 1) / page * page;
    // Private, writable VM is required for Metal's no-copy shared-memory buffer API.
    // Kernels never write weights; the underlying checkpoint is opened read-only.
    void *p = mmap(NULL, *mapped_length, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { snprintf(fm_error_text, sizeof(fm_error_text), "Cannot map checkpoint file"); return NULL; }
    return p;
}
void fm_unmap(void *bytes, size_t length) { munmap(bytes, length); }

// ---- decode climb 2 (c2-decode): asynchronous commits, waits and the probes'
// dispatch policy. Additive: nothing above calls these, and fm_dispatch /
// fm_finish behave exactly as before. Profiled or replaying contexts are refused
// (fm_d2_dispatch falls back to fm_dispatch). Pending commits are per process:
// one context at a time may have them; it must drain them before fm_close.
static struct {
    void *owner;
    id<MTLCommandBuffer> commands[FM_D2_PENDING];
    double committed[FM_D2_PENDING];
    size_t count;
} fm_d2_pending;
static struct { void *owner; id<MTLSharedEvent> event; double signaled; } fm_d2_event;
static struct { void *owner; id<MTLSharedEvent> event; uint64_t seq; } fm_d2_done_event;

static double fm_d2_host_seconds(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}

int fm_d2_dispatch(void *opaque, const char *name, void *const *buffers, size_t count,
                   const void *params, size_t param_size, size_t threads, size_t group, int flags) {
    FMContext *c = opaque;
#if FM_HAS_METAL4
    if (c->m4 && !c->profile && !c->replay) {
        if (@available(macOS 26.0, iOS 26.0, *)) {
            return m4_dispatch_common(c, name, buffers, count, params, param_size, threads, group, NULL, 0, flags);
        }
    }
#endif
    if (c->profile || c->replay) return fm_dispatch(opaque, name, buffers, count, params, param_size, threads, group);
    if (!c->encoder && (flags & FM_D2_CONCURRENT)) {
        @autoreleasepool {
            if (!c->command) c->command = [[c->queue commandBuffer] retain];
            c->encoder = [[c->command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] retain];
            if (!c->encoder) { fail(@"Cannot create compute encoder"); return 0; }
            reset_encoder_bindings(c);
        }
    }
    if (!(flags & FM_D2_BARRIER)) c->has_dispatch = 0;
    return dispatch_impl(opaque, name, buffers, count, params, param_size, threads, group);
}

int fm_d2_dispatch_indirect(void *opaque, const char *name, void *const *buffers, size_t count,
                            const void *params, size_t param_size,
                            void *indirect_buf, size_t indirect_off, size_t group, int flags) {
    FMContext *c = opaque;
#if FM_HAS_METAL4
    if (c->m4 && !c->profile && !c->replay) {
        if (@available(macOS 26.0, iOS 26.0, *)) {
            return m4_dispatch_common(c, name, buffers, count, params, param_size, 0, group, indirect_buf, indirect_off, flags);
        }
    }
#endif
    if (c->profile || c->replay) {
        return fm_dispatch_indirect(opaque, name, buffers, count, params, param_size, indirect_buf, indirect_off, group);
    }
    if (!c->encoder && (flags & FM_D2_CONCURRENT)) {
        @autoreleasepool {
            if (!c->command) c->command = [[c->queue commandBuffer] retain];
            c->encoder = [[c->command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] retain];
            if (!c->encoder) { fail(@"Cannot create compute encoder"); return 0; }
            reset_encoder_bindings(c);
        }
    }
    if (!(flags & FM_D2_BARRIER)) c->has_dispatch = 0;
    return dispatch_common_impl(opaque, name, buffers, count, params, param_size, 0, group, indirect_buf, indirect_off);
}

// Commit the open command buffer without waiting; it joins the pending list.
int fm_d2_commit(void *opaque) {
    FMContext *c = opaque;
    @autoreleasepool {
#if FM_HAS_METAL4
        if (c->m4 && !c->profile && !c->replay) {
            if (@available(macOS 26.0, iOS 26.0, *)) {
                return m4_commit(c);
            }
        }
#endif
        if (c->profile || c->replay) { fail(@"fm_d2_commit: not with profiling or replay"); return 0; }
        if (!c->command) return 1;
        if (fm_d2_pending.count && fm_d2_pending.owner != opaque) { fail(@"fm_d2_commit: another context has pending work"); return 0; }
        if (fm_d2_pending.count == FM_D2_PENDING) { fail(@"fm_d2_commit: too many pending command buffers"); return 0; }
        end_encoder(c);
        ++c->submissions;
        fm_d2_pending.committed[fm_d2_pending.count] = fm_d2_host_seconds();
        [c->command commit];
        fm_d2_pending.owner = opaque;
        fm_d2_pending.commands[fm_d2_pending.count++] = c->command; // keeps the retain
        c->command = nil;
        return 1;
    }
}
int fm_d2_flush_async(void *opaque) {
    FMContext *c = opaque;
    @autoreleasepool {
#if FM_HAS_METAL4
        if (c->m4 && !c->profile && !c->replay) {
            if (@available(macOS 26.0, iOS 26.0, *)) {
                return m4_commit(c);
            }
        }
#endif
        if (c->profile || c->replay || !c->command) return 1;
        return fm_d2_commit(opaque);
    }
}
static int fm_d2_retire(FMContext *c, id<MTLCommandBuffer> b, int ok) {
    if (b.status != MTLCommandBufferStatusCompleted) {
        if (ok) fail(b.error.localizedDescription ?: @"Metal command failed");
        ok = 0;
    }
    double begin = b.GPUStartTime, end = b.GPUEndTime;
    if (end >= begin) c->gpu_seconds += end - begin;
    [b release];
    return ok;
}
static void fm_d2_pop(size_t done) {
    memmove(fm_d2_pending.commands, fm_d2_pending.commands + done, (fm_d2_pending.count - done) * sizeof(id));
    memmove(fm_d2_pending.committed, fm_d2_pending.committed + done, (fm_d2_pending.count - done) * sizeof(double));
    fm_d2_pending.count -= done;
}
// Wait, oldest first, until at most `keep` pending commits remain; 0 if any failed.
int fm_d2_drain(void *opaque, size_t keep) {
    FMContext *c = opaque;
    @autoreleasepool {
#if FM_HAS_METAL4
        if (c->m4 && !c->profile && !c->replay) {
            if (@available(macOS 26.0, iOS 26.0, *)) {
                return m4_drain(c, keep);
            }
        }
#endif
        if (!fm_d2_pending.count || fm_d2_pending.owner != opaque) return 1;
        int ok = 1;
        size_t done = 0;
        while (fm_d2_pending.count - done > keep) {
            id<MTLCommandBuffer> b = fm_d2_pending.commands[done++];
            [b waitUntilCompleted];
            ok = fm_d2_retire(c, b, ok);
        }
        fm_d2_pop(done);
        return ok;
    }
}
size_t fm_d2_pending_count(void *opaque) {
    FMContext *c = opaque;
#if FM_HAS_METAL4
    if (@available(macOS 26.0, iOS 26.0, *)) {
        if (c && c->m4) return m4_state(c)->pending_count;
    }
#else
    (void)c;
#endif
    return fm_d2_pending.owner == opaque ? fm_d2_pending.count : 0;
}

// Spin until the word at `watch` leaves `sentinel` or pending buffer `index`
// (0 = oldest) reaches a final status; 0 if that buffer failed.
int fm_d2_spin(void *opaque, size_t index, const volatile uint32_t *watch, uint32_t sentinel) {
    FMContext *c = opaque;
#if FM_HAS_METAL4
    if (c && c->m4) { fail(@"fm_d2_spin: unsupported on Metal 4 context"); return 0; }
#else
    (void)c;
#endif
    if (fm_d2_pending.owner != opaque || index >= fm_d2_pending.count) { fail(@"fm_d2_spin: no such pending buffer"); return 0; }
    id<MTLCommandBuffer> b = fm_d2_pending.commands[index];
    while (__atomic_load_n(watch, __ATOMIC_ACQUIRE) == sentinel && b.status < MTLCommandBufferStatusCompleted) {}
    if (b.status >= MTLCommandBufferStatusCompleted && b.status != MTLCommandBufferStatusCompleted) {
        @autoreleasepool {
            fail(b.error.localizedDescription ?: @"Metal command failed");
        }
        return 0;
    }
    return 1;
}
// Release the leading pending buffers that have finished; 0 if any failed.
int fm_d2_reap(void *opaque) {
    FMContext *c = opaque;
    if (fm_d2_pending.owner != opaque) return 1;
    @autoreleasepool {
        int ok = 1;
        size_t done = 0;
        while (done < fm_d2_pending.count && fm_d2_pending.commands[done].status >= MTLCommandBufferStatusCompleted)
            ok = fm_d2_retire(c, fm_d2_pending.commands[done++], ok);
        fm_d2_pop(done);
        return ok;
    }
}

// d2-probe: finish the open command buffer and wait (spin on its status, or
// waitUntilCompleted); times: commit, GPU start, GPU end, return (host seconds
// on the GPUStartTime clock).
int fm_d2_finish(void *opaque, int spin, double *times) {
    FMContext *c = opaque;
    @autoreleasepool {
        if (c->profile || c->replay || !c->command) return fm_finish(opaque);
        end_encoder(c);
        ++c->submissions;
        id<MTLCommandBuffer> b = c->command;
        double t0 = fm_d2_host_seconds();
        [b commit];
        if (spin) { while (b.status < MTLCommandBufferStatusCompleted) {} }
        [b waitUntilCompleted];
        double t1 = fm_d2_host_seconds();
        if (times) { times[0] = t0; times[1] = b.GPUStartTime; times[2] = b.GPUEndTime; times[3] = t1; }
        c->command = nil;
        return fm_d2_retire(c, b, 1);
    }
}
static int fm_d2_retire_range(FMContext *c, size_t count, double t_spin_done, size_t split_count,
                                double *first_gpu_s, double *second_gpu_s) {
    if (first_gpu_s) *first_gpu_s = 0.0;
    if (second_gpu_s) *second_gpu_s = 0.0;
    if (count == 0 || count > fm_d2_pending.count || fm_d2_pending.owner != (void *)c) return 1;
    static int bubble_trace = -1;
    if (bubble_trace < 0) {
        const char *env = getenv("NANO_D2_BUBBLE_TRACE");
        bubble_trace = (env != NULL && env[0] == '1') ? 1 : 0;
    }
    static double prev_gpu_end = 0.0;
    id<MTLCommandBuffer> last = fm_d2_pending.commands[count - 1];
    double t_wait_done = 0.0;
    [last waitUntilCompleted];
    if (bubble_trace == 1) t_wait_done = fm_d2_host_seconds();
    int ok = 1;
    double prev_cb_end = 0.0, last_end = 0.0, cb0_start = 0.0;
    for (size_t i = 0; i < count; ++i) {
        id<MTLCommandBuffer> b = fm_d2_pending.commands[i];
        [b waitUntilCompleted];
        double begin = b.GPUStartTime, end = b.GPUEndTime;
        double dur = (b.status == MTLCommandBufferStatusCompleted && end >= begin) ? (end - begin) : 0.0;
        if (bubble_trace == 1) {
            double commit_to_start = (begin - fm_d2_pending.committed[i]) * 1e6;
            if (i == 0) {
                cb0_start = begin;
                double prev_gap = (prev_gpu_end > 0.0) ? (begin - prev_gpu_end) * 1e6 : 0.0;
                fprintf(stderr, "BUBBLE_TRACE n_cb=%zu split=%zu prev_to_cb0=%.1fus | cb0 dur=%.1fus c2s=%.1fus",
                        count, split_count, prev_gap, dur * 1e6, commit_to_start);
            } else {
                double gap_prev = (begin - prev_cb_end) * 1e6;
                double commit_minus_prev = (fm_d2_pending.committed[i] - prev_cb_end) * 1e6;
                fprintf(stderr, " | cb%zu dur=%.1fus c2s=%.1fus gap_%zu_%zu=%.1fus cmp=%.1fus",
                        i, dur * 1e6, commit_to_start, i - 1, i, gap_prev, commit_minus_prev);
            }
            prev_cb_end = end;
            last_end = end;
        }
        if (i < split_count) {
            if (first_gpu_s) *first_gpu_s += dur;
        } else {
            if (second_gpu_s) *second_gpu_s += dur;
        }
        ok = fm_d2_retire(c, b, ok);
    }
    if (bubble_trace == 1) {
        double spin_gap = (t_spin_done - last_end) * 1e6;
        double wait_gap = (t_wait_done - last_end) * 1e6;
        double span_us = (last_end - cb0_start) * 1e6;
        fprintf(stderr, " | cb_last_to_spin=%.1fus cb_last_to_wait=%.1fus span=%.1fus\n",
                spin_gap, wait_gap, span_us);
        prev_gpu_end = last_end;
    }
    fm_d2_pop(count);
    return ok;
}
int fm_d2_finish_split(void *opaque, int spin, size_t split_count, double *first_gpu_s, double *second_gpu_s) {
    FMContext *c = opaque;
    if (first_gpu_s) *first_gpu_s = 0.0;
    if (second_gpu_s) *second_gpu_s = 0.0;
    @autoreleasepool {
#if FM_HAS_METAL4
        if (c->m4 && !c->profile && !c->replay) {
            if (@available(macOS 26.0, iOS 26.0, *)) {
                return m4_finish(c);
            }
        }
#endif
        if (c->profile || c->replay) return fm_finish(opaque);
        if (c->command && !fm_d2_commit(opaque)) return 0;
        if (!fm_d2_pending.count || fm_d2_pending.owner != opaque) return 1;
        id<MTLCommandBuffer> last = fm_d2_pending.commands[fm_d2_pending.count - 1];
        if (spin) { while (last.status < MTLCommandBufferStatusCompleted) {} }
        double t_spin_done = fm_d2_host_seconds();
        return fm_d2_retire_range(c, fm_d2_pending.count, t_spin_done, split_count, first_gpu_s, second_gpu_s);
    }
}
int fm_d2_can_spin_async(void *opaque) {
    FMContext *c = opaque;
#if FM_HAS_METAL4
    if (c && c->m4) return 0;
#endif
    return (c && !c->profile && !c->replay) ? 1 : 0;
}
int fm_d2_commit_and_spin(void *opaque, const volatile uint32_t *watch, uint32_t target_val,
                          size_t *out_count, double *out_wake_s) {
    (void)watch; (void)target_val;
    FMContext *c = opaque;
    if (out_count) *out_count = 0;
    if (out_wake_s) *out_wake_s = 0.0;
    @autoreleasepool {
#if FM_HAS_METAL4
        if (c && c->m4) { fail(@"fm_d2_commit_and_spin: unsupported on Metal 4 context"); return 0; }
#endif
        if (c->profile || c->replay) { fail(@"fm_d2_commit_and_spin: not with profiling or replay"); return 0; }
        uint64_t sig = 0;
        if (c->command) {
            end_encoder(c);
            if (fm_d2_done_event.owner != opaque || !fm_d2_done_event.event) {
                [fm_d2_done_event.event release];
                fm_d2_done_event.event = [c->device newSharedEvent];
                fm_d2_done_event.owner = opaque;
                fm_d2_done_event.seq = 0;
            }
            if (fm_d2_done_event.event) {
                sig = ++fm_d2_done_event.seq;
                [c->command encodeSignalEvent:fm_d2_done_event.event value:sig];
            }
            if (!fm_d2_commit(opaque)) return 0;
        }
        if (!fm_d2_pending.count || fm_d2_pending.owner != opaque) return 1;
        size_t n = fm_d2_pending.count;
        id<MTLCommandBuffer> last = fm_d2_pending.commands[n - 1];
        if (sig != 0 && fm_d2_done_event.event) {
            while (fm_d2_done_event.event.signaledValue < sig && last.status < MTLCommandBufferStatusCompleted) {}
        } else {
            while (last.status < MTLCommandBufferStatusCompleted) {}
        }
        double wake_s = fm_d2_host_seconds();
        if (out_count) *out_count = n;
        if (out_wake_s) *out_wake_s = wake_s;
        if (last.status == MTLCommandBufferStatusError) {
            fail(last.error.localizedDescription ?: @"Metal command failed");
            return 0;
        }
        return 1;
    }
}
int fm_d2_retire_prefix(void *opaque, size_t count, size_t split_count, double wake_s,
                        double *first_gpu_s, double *second_gpu_s) {
    FMContext *c = opaque;
    @autoreleasepool {
        return fm_d2_retire_range(c, count, wake_s, split_count, first_gpu_s, second_gpu_s);
    }
}
// d2-probe: shared-event gating. fm_d2_gate makes the open (or a new) command
// buffer wait, before its dispatches, until the event reaches `value`;
// fm_d2_signal sets it from the host.
int fm_d2_gate(void *opaque, uint64_t value) {
    FMContext *c = opaque;
    @autoreleasepool {
#if FM_HAS_METAL4
        if (c && c->m4) { fail(@"fm_d2_gate: unsupported on Metal 4 context"); return 0; }
#endif
        if (c->profile || c->replay || c->encoder) { fail(@"fm_d2_gate: needs a context with no open encoder"); return 0; }
        if (fm_d2_event.owner != opaque) {
            [fm_d2_event.event release];
            fm_d2_event.event = [c->device newSharedEvent];
            fm_d2_event.owner = opaque;
            if (!fm_d2_event.event) { fail(@"Cannot create shared event"); return 0; }
        }
        if (!c->command) c->command = [[c->queue commandBuffer] retain];
        [c->command encodeWaitForEvent:fm_d2_event.event value:value];
        return 1;
    }
}
int fm_d2_signal(void *opaque, uint64_t value) {
    if (fm_d2_event.owner != opaque) { fail(@"fm_d2_signal: no event"); return 0; }
    fm_d2_event.signaled = fm_d2_host_seconds();
    fm_d2_event.event.signaledValue = value;
    return 1;
}
// d2-probe: wait for the oldest pending commit; times as fm_d2_finish, with the
// commit time replaced by a later signal's.
int fm_d2_wait_oldest(void *opaque, int spin, double *times) {
    FMContext *c = opaque;
    @autoreleasepool {
        if (!fm_d2_pending.count || fm_d2_pending.owner != opaque) { fail(@"fm_d2_wait_oldest: nothing pending"); return 0; }
        id<MTLCommandBuffer> b = fm_d2_pending.commands[0];
        if (spin) { while (b.status < MTLCommandBufferStatusCompleted) {} }
        [b waitUntilCompleted];
        double t1 = fm_d2_host_seconds();
        if (times) {
            double t0 = fm_d2_pending.committed[0];
            if (fm_d2_event.owner == opaque && fm_d2_event.signaled > t0) t0 = fm_d2_event.signaled;
            times[0] = t0; times[1] = b.GPUStartTime; times[2] = b.GPUEndTime; times[3] = t1;
        }
        int ok = fm_d2_retire(c, b, 1);
        fm_d2_pop(1);
        return ok;
    }
}
uint64_t fm_recommended_working_set_size(void *opaque) {
    FMContext *c = opaque;
    return c ? (uint64_t)[c->device recommendedMaxWorkingSetSize] : 0;
}
uint64_t fm_available_memory_bytes(void *opaque) {
    FMContext *c = opaque;
    return c ? fm_effective_mem_budget(c->device) : 0;
}
uint64_t fm_current_allocated_size(void *opaque) {
    FMContext *c = opaque;
    return c ? (uint64_t)[c->device currentAllocatedSize] : 0;
}
uint64_t fm_phys_footprint_bytes(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (uint64_t)info.phys_footprint;
    }
    return 0;
}
int fm_is_metal4(void *opaque) {
    FMContext *c = opaque;
#if FM_HAS_METAL4
    return (c && c->m4) ? 1 : 0;
#else
    (void)c;
    return 0;
#endif
}
int fm_mpp_mode(void *opaque) {
    FMContext *c = opaque;
    return c ? c->mpp_mode : 0;
}
int fm_is_apple10(void *opaque) {
    FMContext *c = opaque;
    return c ? c->is_apple10 : 0;
}
int fm_blit_copy(void *opaque, void *src, size_t src_off, void *dst, size_t dst_off, size_t size) {
    FMContext *c = opaque;
    if (!c || !src || !dst) return 0;
    if (size == 0) return 1;
    @autoreleasepool {
#if FM_HAS_METAL4
        if (c->m4 && !c->profile && !c->replay) {
            if (@available(macOS 26.0, iOS 26.0, *)) {
                return m4_blit_copy(c, src, src_off, dst, dst_off, size);
            }
        }
#endif
        end_encoder(c);
        if (!c->command) c->command = [[c->queue commandBuffer] retain];
        id<MTLBlitCommandEncoder> bl = [c->command blitCommandEncoder];
        if (!bl) { fail(@"Cannot create blit encoder"); return 0; }
        [bl copyFromBuffer:(id<MTLBuffer>)src sourceOffset:src_off
                  toBuffer:(id<MTLBuffer>)dst destinationOffset:dst_off size:size];
        [bl endEncoding];
        return 1;
    }
}

static void fm_d2_cleanup_owner(void *opaque) {
    if (fm_d2_pending.owner == opaque) fm_d2_drain(opaque, 0);
    if (fm_d2_event.owner == opaque) {
        [fm_d2_event.event release];
        fm_d2_event.event = nil;
        fm_d2_event.owner = NULL;
        fm_d2_event.signaled = 0.0;
    }
    if (fm_d2_done_event.owner == opaque) {
        [fm_d2_done_event.event release];
        fm_d2_done_event.event = nil;
        fm_d2_done_event.owner = NULL;
        fm_d2_done_event.seq = 0;
    }
}
