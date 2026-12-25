// Native Apple ImageIO / CoreGraphics image decoder, PNG encoder (file and
// memory), and Foundation/CoreFoundation UTF-8 NFC normalizer for nano models.
// Zero third-party dependencies; decodes PNG, JPEG, WebP, HEIC, TIFF, GIF, BMP
// from local files, in-memory byte buffers, and http(s):// URLs.
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const size_t FM_MAX_REMOTE_IMAGE_BYTES = 32u * 1024u * 1024u;

static int orientation_swaps_axes(int orient) {
    return orient >= 5 && orient <= 8;
}

static CGAffineTransform orientation_transform(int orient, size_t w, size_t h) {
    CGAffineTransform t = CGAffineTransformIdentity;
    switch (orient) {
        case 2: // Flip horizontal
            t = CGAffineTransformTranslate(t, (CGFloat)w, 0);
            t = CGAffineTransformScale(t, -1, 1);
            break;
        case 3: // Rotate 180
            t = CGAffineTransformTranslate(t, (CGFloat)w, (CGFloat)h);
            t = CGAffineTransformRotate(t, (CGFloat)M_PI);
            break;
        case 4: // Flip vertical
            t = CGAffineTransformTranslate(t, 0, (CGFloat)h);
            t = CGAffineTransformScale(t, 1, -1);
            break;
        case 5: // Transpose
            t = CGAffineTransformTranslate(t, 0, (CGFloat)h);
            t = CGAffineTransformRotate(t, (CGFloat)(-M_PI_2));
            t = CGAffineTransformScale(t, -1, 1);
            break;
        case 6: // Rotate 90 CW (in CG bottom-left coords: translate then rotate -pi/2)
            t = CGAffineTransformTranslate(t, 0, (CGFloat)h);
            t = CGAffineTransformRotate(t, (CGFloat)(-M_PI_2));
            break;
        case 7: // Transverse
            t = CGAffineTransformTranslate(t, (CGFloat)w, 0);
            t = CGAffineTransformRotate(t, (CGFloat)M_PI_2);
            t = CGAffineTransformScale(t, -1, 1);
            break;
        case 8: // Rotate 270 CW (90 CCW)
            t = CGAffineTransformTranslate(t, (CGFloat)w, 0);
            t = CGAffineTransformRotate(t, (CGFloat)M_PI_2);
            break;
        default:
            break;
    }
    return t;
}

static void fill_checkerboard_rgba(uint32_t *pixels, size_t w, size_t h) {
    // Little-endian RGBA8888: R,G,B=204/153, A=255.
    const uint32_t light = 0xFFCCCCCCu;
    const uint32_t dark = 0xFF999999u;
    if (w == 0 || h == 0) return;

    // Fill first row of light-leading phase and first row of dark-leading phase,
    // then memcpy entire scanlines for all remaining rows.
    uint32_t *row0 = pixels;
    for (size_t x = 0; x < w; x++) {
        row0[x] = ((x >> 3) & 1u) == 0u ? light : dark;
    }
    size_t row_bytes = w * sizeof(uint32_t);
    size_t first_dark_y = (h > 8) ? 8 : h;
    for (size_t y = 1; y < first_dark_y; y++) {
        memcpy(pixels + y * w, row0, row_bytes);
    }
    if (first_dark_y < h) {
        uint32_t *row_dark = pixels + first_dark_y * w;
        for (size_t x = 0; x < w; x++) {
            row_dark[x] = ((x >> 3) & 1u) == 0u ? dark : light;
        }
        for (size_t y = first_dark_y + 1; y < h; y++) {
            const uint32_t *src = (((y >> 3) & 1u) == 0u) ? row0 : row_dark;
            memcpy(pixels + y * w, src, row_bytes);
        }
    }
}

// Decodes directly to packed RGBA8888 (4 bytes/pixel) with zero extra RGB unpack copy.
static int decode_cg_image_source_rgba(CGImageSourceRef src, uint8_t **out_rgba, uint32_t *out_w, uint32_t *out_h) {
    if (!src) return 0;

    int orient = 1;
    CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
    if (props) {
        CFNumberRef num = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyOrientation);
        if (num) CFNumberGetValue(num, kCFNumberIntType, &orient);
        CFRelease(props);
    }

    CGImageRef image = CGImageSourceCreateImageAtIndex(src, 0, NULL);
    if (!image) return 0;

    size_t raw_w = CGImageGetWidth(image);
    size_t raw_h = CGImageGetHeight(image);
    if (raw_w == 0 || raw_h == 0 || raw_w > 32768 || raw_h > 32768) {
        CGImageRelease(image);
        return 0;
    }

    size_t w = orientation_swaps_axes(orient) ? raw_h : raw_w;
    size_t h = orientation_swaps_axes(orient) ? raw_w : raw_h;

    size_t rgba_bytes = w * h * 4;
    CGImageAlphaInfo alpha = CGImageGetAlphaInfo(image);
    int has_alpha = (alpha == kCGImageAlphaPremultipliedLast ||
                     alpha == kCGImageAlphaPremultipliedFirst ||
                     alpha == kCGImageAlphaLast ||
                     alpha == kCGImageAlphaFirst ||
                     alpha == kCGImageAlphaOnly);
    uint8_t *rgba = (uint8_t *)(has_alpha ? malloc(rgba_bytes) : calloc(rgba_bytes, 1));
    if (!rgba) {
        CGImageRelease(image);
        return 0;
    }
    if (has_alpha) {
        fill_checkerboard_rgba((uint32_t *)rgba, w, h);
    }

    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGBitmapInfo bi = (CGBitmapInfo)(kCGBitmapByteOrder32Big | kCGImageAlphaNoneSkipLast);
    CGContextRef ctx = CGBitmapContextCreate(rgba, w, h, 8, w * 4, cs, bi);
    CGColorSpaceRelease(cs);
    if (!ctx) {
        free(rgba);
        CGImageRelease(image);
        return 0;
    }

    CGContextSetInterpolationQuality(ctx, kCGInterpolationNone);
    if (orient != 1) {
        CGAffineTransform t = orientation_transform(orient, w, h);
        CGContextConcatCTM(ctx, t);
    }
    CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)raw_w, (CGFloat)raw_h), image);
    CGContextRelease(ctx);
    CGImageRelease(image);

    *out_rgba = rgba;
    *out_w = (uint32_t)w;
    *out_h = (uint32_t)h;
    return 1;
}

int fm_load_image_rgba(const char *path, uint8_t **out_rgba, uint32_t *out_w, uint32_t *out_h) {
    if (!path || !out_rgba || !out_w || !out_h) return 0;
    *out_rgba = NULL;
    *out_w = 0;
    *out_h = 0;

    NSAutoreleasePool *pool = [[NSAutoreleasePool alloc] init];
    NSString *nsPath = [NSString stringWithUTF8String:path];
    if (!nsPath) {
        [pool drain];
        return 0;
    }
    NSURL *url = [NSURL fileURLWithPath:nsPath];
    CGImageSourceRef src = CGImageSourceCreateWithURL((CFURLRef)url, NULL);
    int ok = decode_cg_image_source_rgba(src, out_rgba, out_w, out_h);
    if (src) CFRelease(src);
    [pool drain];
    return ok;
}

int fm_load_image_rgba_bytes(const uint8_t *data, size_t len, uint8_t **out_rgba, uint32_t *out_w, uint32_t *out_h) {
    if (!data || len == 0 || !out_rgba || !out_w || !out_h) return 0;
    *out_rgba = NULL;
    *out_w = 0;
    *out_h = 0;

    NSAutoreleasePool *pool = [[NSAutoreleasePool alloc] init];
    CFDataRef cfData = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, (CFIndex)len, kCFAllocatorNull);
    if (!cfData) {
        [pool drain];
        return 0;
    }
    CGImageSourceRef src = CGImageSourceCreateWithData(cfData, NULL);
    int ok = decode_cg_image_source_rgba(src, out_rgba, out_w, out_h);
    if (src) CFRelease(src);
    CFRelease(cfData);
    [pool drain];
    return ok;
}

int fm_load_image_rgba_url(const char *url_str, uint8_t **out_rgba, uint32_t *out_w, uint32_t *out_h) {
    if (!url_str || !out_rgba || !out_w || !out_h) return 0;
    *out_rgba = NULL;
    *out_w = 0;
    *out_h = 0;

    NSAutoreleasePool *pool = [[NSAutoreleasePool alloc] init];
    NSString *nsUrl = [NSString stringWithUTF8String:url_str];
    if (!nsUrl) {
        [pool drain];
        return 0;
    }
    NSURL *url = [NSURL URLWithString:nsUrl];
    NSString *scheme = [[url scheme] lowercaseString];
    if (!url || (![scheme isEqualToString:@"http"] && ![scheme isEqualToString:@"https"])) {
        [pool drain];
        return 0;
    }

    NSURLSessionConfiguration *cfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
    cfg.timeoutIntervalForRequest = 30.0;
    cfg.timeoutIntervalForResource = 60.0;
    cfg.URLCache = nil;
    cfg.HTTPCookieStorage = nil;
    NSURLSession *session = [NSURLSession sessionWithConfiguration:cfg];

    __block NSData *fetched = nil;
    __block int fetch_ok = 0;
    NSConditionLock *lock = [[NSConditionLock alloc] initWithCondition:0];

    NSURLSessionDataTask *task = [session dataTaskWithURL:url completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
        if (!error && data && [data length] > 0 && [data length] <= FM_MAX_REMOTE_IMAGE_BYTES) {
            if ([response isKindOfClass:[NSHTTPURLResponse class]]) {
                NSInteger code = [(NSHTTPURLResponse *)response statusCode];
                if (code >= 200 && code < 300) {
                    fetched = [data retain];
                    fetch_ok = 1;
                }
            }
        }
        [lock lock];
        [lock unlockWithCondition:1];
    }];
    [task resume];

    BOOL finished = [lock lockWhenCondition:1 beforeDate:[NSDate dateWithTimeIntervalSinceNow:65.0]];
    if (finished) {
        [lock unlock];
    } else {
        [task cancel];
    }
    [session invalidateAndCancel];
    [lock release];

    int ok = 0;
    if (finished && fetch_ok && fetched) {
        ok = fm_load_image_rgba_bytes((const uint8_t *)[fetched bytes], [fetched length], out_rgba, out_w, out_h);
    }
    if (fetched) [fetched release];
    [pool drain];
    return ok;
}

void fm_free_image(uint8_t *pixels) {
    free(pixels);
}

int fm_write_png_rgb(const char *path, const uint8_t *rgb, size_t width, size_t height) {
    if (!path || !rgb || width == 0 || height == 0) return 0;
    if (width > SIZE_MAX / 4u) return 0;
    size_t row_bytes = width * 4u;
    if (height > SIZE_MAX / row_bytes) return 0;
    size_t rgba_bytes = row_bytes * height;
    size_t pixel_count = width * height;

    uint8_t *rgba = (uint8_t *)malloc(rgba_bytes);
    if (!rgba) return 0;
    for (size_t i = 0; i < pixel_count; i++) {
        rgba[i * 4u + 0u] = rgb[i * 3u + 0u];
        rgba[i * 4u + 1u] = rgb[i * 3u + 1u];
        rgba[i * 4u + 2u] = rgb[i * 3u + 2u];
        rgba[i * 4u + 3u] = 255u;
    }

    int ok = 0;
    NSAutoreleasePool *pool = [[NSAutoreleasePool alloc] init];
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = NULL;
    CGImageRef image = NULL;
    CGImageDestinationRef dst = NULL;

    if (!cs) goto done;
    CGBitmapInfo bi = (CGBitmapInfo)(kCGBitmapByteOrder32Big | kCGImageAlphaNoneSkipLast);
    ctx = CGBitmapContextCreate(rgba, width, height, 8, row_bytes, cs, bi);
    if (!ctx) goto done;
    image = CGBitmapContextCreateImage(ctx);
    if (!image) goto done;

    NSString *nsPath = [NSString stringWithUTF8String:path];
    if (!nsPath) goto done;
    NSURL *url = [NSURL fileURLWithPath:nsPath];
    if (!url) goto done;

    dst = CGImageDestinationCreateWithURL((CFURLRef)url, CFSTR("public.png"), 1, NULL);
    if (!dst) goto done;
    CGImageDestinationAddImage(dst, image, NULL);
    ok = CGImageDestinationFinalize(dst) ? 1 : 0;

done:
    if (dst) CFRelease(dst);
    if (image) CGImageRelease(image);
    if (ctx) CGContextRelease(ctx);
    if (cs) CGColorSpaceRelease(cs);
    [pool drain];
    free(rgba);
    return ok;
}

uint8_t *fm_encode_png_rgb(const uint8_t *rgb, uint32_t width, uint32_t height, size_t *out_len) {
    if (out_len) *out_len = 0;
    if (!rgb || !out_len || width == 0 || height == 0) return NULL;
    if ((size_t)width > SIZE_MAX / 4u) return NULL;
    size_t row_bytes = (size_t)width * 4u;
    if ((size_t)height > SIZE_MAX / row_bytes) return NULL;
    size_t rgba_bytes = row_bytes * (size_t)height;
    size_t pixel_count = (size_t)width * (size_t)height;

    uint8_t *rgba = (uint8_t *)malloc(rgba_bytes);
    if (!rgba) return NULL;
    for (size_t i = 0; i < pixel_count; i++) {
        rgba[i * 4u + 0u] = rgb[i * 3u + 0u];
        rgba[i * 4u + 1u] = rgb[i * 3u + 1u];
        rgba[i * 4u + 2u] = rgb[i * 3u + 2u];
        rgba[i * 4u + 3u] = 255u;
    }

    uint8_t *out = NULL;
    NSAutoreleasePool *pool = [[NSAutoreleasePool alloc] init];
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    if (!cs) cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = NULL;
    CGImageRef image = NULL;
    CFMutableDataRef data = NULL;
    CGImageDestinationRef dst = NULL;

    if (!cs) goto done;
    CGBitmapInfo bi = (CGBitmapInfo)(kCGBitmapByteOrder32Big | kCGImageAlphaNoneSkipLast);
    ctx = CGBitmapContextCreate(rgba, (size_t)width, (size_t)height, 8, row_bytes, cs, bi);
    if (!ctx) goto done;
    image = CGBitmapContextCreateImage(ctx);
    if (!image) goto done;

    data = CFDataCreateMutable(kCFAllocatorDefault, 0);
    if (!data) goto done;
    dst = CGImageDestinationCreateWithData(data, CFSTR("public.png"), 1, NULL);
    if (!dst) goto done;
    CGImageDestinationAddImage(dst, image, NULL);
    if (!CGImageDestinationFinalize(dst)) goto done;

    CFIndex len = CFDataGetLength(data);
    if (len <= 0) goto done;
    out = (uint8_t *)malloc((size_t)len);
    if (!out) goto done;
    memcpy(out, CFDataGetBytePtr(data), (size_t)len);
    *out_len = (size_t)len;

done:
    if (dst) CFRelease(dst);
    if (data) CFRelease(data);
    if (image) CGImageRelease(image);
    if (ctx) CGContextRelease(ctx);
    if (cs) CGColorSpaceRelease(cs);
    [pool drain];
    free(rgba);
    return out;
}

int fm_normalize_nfc(const uint8_t *src, size_t src_len, uint8_t **out_utf8, size_t *out_len) {
    if (!out_utf8 || !out_len) return 0;
    *out_utf8 = NULL;
    *out_len = 0;

    if (src_len == 0) {
        uint8_t *empty = (uint8_t *)malloc(1u);
        if (!empty) return 0;
        empty[0] = '\0';
        *out_utf8 = empty;
        *out_len = 0;
        return 1;
    }
    if (!src || src_len > (size_t)INTPTR_MAX) return 0;

    CFStringRef s = CFStringCreateWithBytes(kCFAllocatorDefault, src, (CFIndex)src_len,
                                            kCFStringEncodingUTF8, false);
    if (!s) return 0;
    CFMutableStringRef ms = CFStringCreateMutableCopy(kCFAllocatorDefault, 0, s);
    CFRelease(s);
    if (!ms) return 0;

    CFStringNormalize(ms, kCFStringNormalizationFormC);
    CFIndex chars = CFStringGetLength(ms);
    CFRange range = CFRangeMake(0, chars);
    CFIndex needed = 0;
    CFIndex conv = CFStringGetBytes(ms, range, kCFStringEncodingUTF8, 0, false, NULL, 0, &needed);
    if (conv != chars || needed < 0 || (size_t)needed >= SIZE_MAX) {
        CFRelease(ms);
        return 0;
    }

    uint8_t *buf = (uint8_t *)malloc((size_t)needed + 1u);
    if (!buf) {
        CFRelease(ms);
        return 0;
    }
    if (needed > 0) {
        CFIndex written = 0;
        conv = CFStringGetBytes(ms, range, kCFStringEncodingUTF8, 0, false, buf, needed, &written);
        if (conv != chars || written != needed) {
            free(buf);
            CFRelease(ms);
            return 0;
        }
    }
    buf[needed] = '\0';
    CFRelease(ms);

    *out_utf8 = buf;
    *out_len = (size_t)needed;
    return 1;
}

void fm_free_bytes(uint8_t *ptr) {
    free(ptr);
}
