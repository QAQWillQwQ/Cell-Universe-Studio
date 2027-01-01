#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#import <ImageIO/ImageIO.h>
#import <objc/runtime.h>
#import <dlfcn.h>

// Keep the Cocoa implementation behind a C ABI so the packaged Qt/Python
// application can use native macOS glass without depending on PyObjC.

// Prepared once off the main thread, shared by all loader layers (~58 MB).
static NSArray *CGSLoaderImages;
__attribute__((visibility("default")))
int CGSPrepareLoaderFrames(const unsigned char *bytes, size_t size) {
    @autoreleasepool {
        NSMutableArray *frames = [NSMutableArray array];
        size_t offset = 0;
        while (offset + 4 <= size) {
            uint32_t length = 0; memcpy(&length, bytes + offset, 4); offset += 4;
            length = CFSwapInt32LittleToHost(length);
            if (length == 0 || length > size - offset) return 0;
            NSData *data = [NSData dataWithBytes:bytes + offset length:length]; offset += length;
            CGImageSourceRef source = CGImageSourceCreateWithData((__bridge CFDataRef)data, NULL);
            if (!source) return 0;
            NSDictionary *options = @{(id)kCGImageSourceCreateThumbnailFromImageAlways:@YES,
                (id)kCGImageSourceThumbnailMaxPixelSize:@200,
                (id)kCGImageSourceShouldCacheImmediately:@YES};
            CGImageRef image = CGImageSourceCreateThumbnailAtIndex(source, 0, (__bridge CFDictionaryRef)options);
            CFRelease(source);
            if (!image) return 0;
            [frames addObject:(__bridge id)image]; CGImageRelease(image);
        }
        if (offset != size || frames.count != 360) return 0;
        @synchronized (NSProcessInfo.processInfo) { CGSLoaderImages = [frames copy]; }
        return (int)frames.count;
    }
}

static void *CGSGlassAttachmentKey = &CGSGlassAttachmentKey;
static void *CGSGlassRegionPlaneKey = &CGSGlassRegionPlaneKey;

@interface CGSNativeGlassPlane : NSView
@property(nonatomic, weak) NSView *coordinateRoot;
- (void)keepAboveQt:(NSNotification *)notification;
@end

@implementation CGSNativeGlassPlane
- (BOOL)isFlipped { return YES; }
- (NSView *)hitTest:(NSPoint)point { (void)point; return nil; }
- (BOOL)acceptsFirstResponder { return NO; }
- (void)keepAboveQt:(NSNotification *)notification {
    (void)notification;
    NSView *root = self.coordinateRoot;
    if (root != nil && root.subviews.lastObject != self) {
        [root addSubview:self positioned:NSWindowAbove relativeTo:nil];
    }
}
- (void)viewDidMoveToWindow {
    [super viewDidMoveToWindow];
    [[NSNotificationCenter defaultCenter] removeObserver:self name:NSWindowDidUpdateNotification object:nil];
    if (self.window != nil) {
        [[NSNotificationCenter defaultCenter] addObserver:self selector:@selector(keepAboveQt:)
            name:NSWindowDidUpdateNotification object:self.window];
    }
}
- (void)dealloc { [[NSNotificationCenter defaultCenter] removeObserver:self]; }
@end

static CGSNativeGlassPlane *CGSRegionPlaneForHost(NSView *host) {
    NSView *root = host.window.contentView;
    if (root == nil) return nil;
    CGSNativeGlassPlane *plane = objc_getAssociatedObject(root, CGSGlassRegionPlaneKey);
    if (plane == nil) {
        plane = [[CGSNativeGlassPlane alloc] initWithFrame:root.bounds];
        plane.coordinateRoot = root;
        plane.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        plane.wantsLayer = YES;
        plane.layer.backgroundColor = NSColor.clearColor.CGColor;
        objc_setAssociatedObject(root, CGSGlassRegionPlaneKey, plane, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        [root addSubview:plane positioned:NSWindowAbove relativeTo:nil];
    }
    [plane keepAboveQt:nil];
    return plane;
}

// A region belongs to the existing top-level window, never to a Qt child
// window. This keeps scientific QOpenGLWidget backing stores untouched.
@interface CGSNativeGlassRegion : NSView
@property(nonatomic, weak) NSView *coordinateHost;
@property(nonatomic, strong) NSView *glass;
@property(nonatomic, strong) NSVisualEffectView *frosted;
@property(nonatomic, strong) NSTextField *label;
@property(nonatomic, strong) NSImageView *symbol;
@property(nonatomic, strong) CALayer *runCube;
@property(nonatomic, strong) CALayer *runShadow;
@property(nonatomic, strong) CALayer *loaderOrb;
@property(nonatomic, strong) CALayer *loaderTrack;
@property(nonatomic, strong) CALayer *loaderFill;
@property(nonatomic, strong) CALayer *timelineFill;
@property(nonatomic, strong) CALayer *inputSelection;
@property(nonatomic, strong) CALayer *inputCaret;
@property(nonatomic) NSInteger stackingPriority;
@property(nonatomic, strong) NSView *guideInk;
@property(nonatomic, copy) NSString *guideStep;
@property(nonatomic, copy) NSArray *guideContours;
@end

@implementation CGSNativeGlassRegion
- (BOOL)isFlipped { return YES; }
- (NSView *)hitTest:(NSPoint)point { (void)point; return nil; }
- (BOOL)acceptsFirstResponder { return NO; }
@end

// StealthWorm's space button, composited inside the native glass content view.
static void CGSLinkMotion(CALayer *layer, NSString *key, id from, id to,
                          double duration, BOOL reverse, BOOL enabled) {
    if (!enabled) { [layer removeAnimationForKey:key]; return; }
    if ([layer animationForKey:key]) return;
    CABasicAnimation *animation = [CABasicAnimation animationWithKeyPath:key];
    animation.fromValue = from;
    animation.toValue = to;
    animation.duration = duration;
    animation.autoreverses = reverse;
    animation.repeatCount = HUGE_VALF;
    animation.timingFunction = [CAMediaTimingFunction functionWithName:
        reverse ? kCAMediaTimingFunctionEaseInEaseOut : kCAMediaTimingFunctionLinear];
    [layer addAnimation:animation forKey:key];
}

static NSColor *CGSLinkColor(unsigned rgb) {
    return [NSColor colorWithSRGBRed:(rgb >> 16)/255. green:((rgb >> 8)&255)/255.
                               blue:(rgb&255)/255. alpha:1.];
}

// Keep the loader on the symbol plane. The five layers on the glass face
// belong to the star field and its moving rim in both idle and running states.
static void CGSRunLoader(CGSNativeGlassRegion *region, BOOL running) {
    if (!running) {
        [region.runCube removeFromSuperlayer];
        [region.runShadow removeFromSuperlayer];
        region.runCube = nil;
        region.runShadow = nil;
        return;
    }
    NSImageView *host = region.symbol;
    host.image = nil;
    host.wantsLayer = YES;
    CGFloat midX = NSMidX(host.bounds), midY = NSMidY(host.bounds);
    CGFloat down = host.layer.geometryFlipped ? 1. : -1.;
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    if (!region.runCube) {
        region.runShadow = [CALayer layer];
        region.runShadow.bounds = CGRectMake(0, 0, 10, 2);
        region.runShadow.cornerRadius = 1;
        region.runShadow.backgroundColor = [CGSLinkColor(0x52ef93) colorWithAlphaComponent:.48].CGColor;
        [host.layer addSublayer:region.runShadow];
        region.runCube = [CALayer layer];
        region.runCube.bounds = CGRectMake(0, 0, 9, 9);
        region.runCube.cornerRadius = 1.6;
        region.runCube.backgroundColor = CGSLinkColor(0x52ef93).CGColor;
        [host.layer addSublayer:region.runCube];
    }
    region.runShadow.position = CGPointMake(midX, midY + down * 8.);
    region.runCube.position = CGPointMake(midX, midY - down * 4.);
    BOOL motion = !NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion;
    CGSLinkMotion(region.runShadow, @"transform.scale.x", @1., @1.2, .25, YES, motion);
    if (motion && ![region.runCube animationForKey:@"jump"]) {
        CATransform3D land = CATransform3DMakeTranslation(0., down * 7., 0.);
        land = CATransform3DRotate(CATransform3DScale(land, 1., .9, 1.), M_PI_4, 0., 0., 1.);
        CAKeyframeAnimation *jump = [CAKeyframeAnimation animationWithKeyPath:@"transform"];
        jump.values = @[[NSValue valueWithCATransform3D:CATransform3DIdentity],
            [NSValue valueWithCATransform3D:land],
            [NSValue valueWithCATransform3D:CATransform3DMakeRotation(M_PI_2, 0., 0., 1.)]];
        jump.duration = .5;
        jump.repeatCount = HUGE_VALF;
        [region.runCube addAnimation:jump forKey:@"jump"];
    } else if (!motion) {
        [region.runCube removeAnimationForKey:@"jump"];
    }
    [CATransaction commit];
}

static void CGSStyleStarLink(CGSNativeGlassRegion *region, NSGlassEffectView *glass,
                             BOOL hovered, BOOL pressed, BOOL enabled, BOOL still) API_AVAILABLE(macos(26.0)) {
    CALayer *face = glass.contentView.layer;
    CGRect bounds = region.bounds;
    CGFloat w = CGRectGetWidth(bounds), h = CGRectGetHeight(bounds);
    if (w < 6 || h < 6) return;
    BOOL motion = enabled && !still && !NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion;
    if (still) [region.layer removeAnimationForKey:@"linkZoom"];
    NSColor *pink = CGSLinkColor(0xfe53bb), *purple = CGSLinkColor(0x8f51ea);
    glass.cornerRadius = h/2.;
    glass.layer.cornerRadius = h/2.;
    glass.layer.masksToBounds = YES;
    glass.tintColor = [CGSLinkColor(0x212121) colorWithAlphaComponent:hovered ? .78 : .57];
    face.cornerRadius = h/2.;
    face.masksToBounds = YES;
    BOOL fresh = face.sublayers.count == 0;
    if (fresh) {
        for (int i=0; i<2; ++i) {
            CAGradientLayer *light = [CAGradientLayer layer];
            light.type = kCAGradientLayerRadial;
            light.startPoint = CGPointMake(.5,.5);
            light.endPoint = CGPointMake(1.,1.);
            [face addSublayer:light];
        }
        for (int i=0; i<2; ++i) {
            CAShapeLayer *stars = [CAShapeLayer layer];
            stars.fillColor = NSColor.whiteColor.CGColor;
            [face addSublayer:stars];
        }
        CAGradientLayer *rim = [CAGradientLayer layer];
        rim.mask = [CAShapeLayer layer];
        [face addSublayer:rim];
    }
    NSArray *layers = face.sublayers;
    if (layers.count != 5) return;
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    for (int i=0; i<2; ++i) {
        CAGradientLayer *light = layers[i];
        NSColor *ink = i && !pressed ? purple : pink;
        light.colors = @[(id)[ink colorWithAlphaComponent:.63].CGColor,
                         (id)[ink colorWithAlphaComponent:0].CGColor];
        light.frame = CGRectMake(w*(i*.36-.08), -h*.28, w*.8, h*1.56);
        CGSLinkMotion(light, @"transform.scale", @.75, @1., 2., YES, motion);
        CAShapeLayer *stars = layers[2+i];
        CGFloat side = ceil(hypot(w,h)/20.)*20.+40.;
        if (CGRectGetWidth(stars.bounds) != side) {
            stars.bounds = CGRectMake(0,0,side,side);
            CGMutablePathRef dots = CGPathCreateMutable();
            for (int y=0; y<side; y+=20)
                for (int x=0; x<side; x+=20)
                    CGPathAddEllipseInRect(dots,NULL,CGRectMake(x+4+i*7,y+3+i*9,1.3,1.3));
            stars.path = dots; CGPathRelease(dots);
        }
        stars.position = CGPointMake(w/2.,h/2.);
        stars.opacity = (hovered ? .88 : .45)/(i+1);
        if (i) CGSLinkMotion(stars, @"transform.rotation.z", @0., @(-2*M_PI), 90., NO, motion);
        else CGSLinkMotion(stars, @"transform.translation.y", @0., @(-20.), 60./108., NO, motion);
    }
    CAGradientLayer *rim = layers.lastObject;
    rim.frame = bounds;
    rim.colors = pressed ? @[(id)pink.CGColor,(id)pink.CGColor] :
        @[(id)CGSLinkColor(0xffdb3b).CGColor,(id)pink.CGColor,(id)purple.CGColor,(id)CGSLinkColor(0x0044ff).CGColor];
    rim.locations = pressed ? nil : @[@.10,@.45,@.67,@.87];
    rim.startPoint = CGPointMake(-.3,0.);
    rim.endPoint = CGPointMake(1.,1.);
    CGSLinkMotion(rim, @"startPoint", [NSValue valueWithPoint:NSMakePoint(-.3,0)],
                  [NSValue valueWithPoint:NSMakePoint(.7,.7)], 2.5, YES, motion && !pressed);
    CAShapeLayer *mask = (CAShapeLayer *)rim.mask;
    CGRect inset = CGRectInset(bounds,2,2);
    CGPathRef outline = CGPathCreateWithRoundedRect(inset,h/2.-2,h/2.-2,NULL);
    mask.path = outline; CGPathRelease(outline);
    mask.fillColor = NSColor.clearColor.CGColor;
    mask.strokeColor = NSColor.whiteColor.CGColor;
    mask.lineWidth = 4.;
    region.label.textColor = NSColor.whiteColor;
    region.symbol.contentTintColor = NSColor.whiteColor;
    region.label.wantsLayer = YES;
    region.label.layer.shadowColor = NSColor.whiteColor.CGColor;
    region.label.layer.shadowOpacity = .7;
    region.label.layer.shadowOffset = CGSizeZero;
    region.label.layer.shadowRadius = 2.;
    // AppKit's rectangular sampling surface must not supply the glow outline.
    CGPathRef pill = CGPathCreateWithRoundedRect(bounds, h/2., h/2., NULL);
    region.layer.shadowPath = pill;
    CGPathRelease(pill);
    region.layer.shadowColor = pink.CGColor;
    region.layer.shadowOpacity = enabled ? (hovered ? .58 : .27) : 0.;
    region.layer.shadowRadius = hovered ? 10. : 6.;
    face.opacity = enabled ? 1. : .38;
    // Scale around the center inside the button's fixed layout and hit box.
    CGFloat scale = hovered && enabled ? 1. : 1./1.1;
    CATransform3D target = CATransform3DMakeTranslation(w/2.,h/2.,0);
    target = CATransform3DScale(target,scale,scale,1);
    target = CATransform3DTranslate(target,-w/2.,-h/2.,0);
    if (!CATransform3DEqualToTransform(region.layer.sublayerTransform,target)) {
        if (motion && !fresh) {
            CABasicAnimation *zoom = [CABasicAnimation animationWithKeyPath:@"sublayerTransform"];
            zoom.fromValue = [NSValue valueWithCATransform3D:(region.layer.presentationLayer ?: region.layer).sublayerTransform];
            zoom.toValue = [NSValue valueWithCATransform3D:target];
            zoom.duration = .5;
            zoom.timingFunction = [CAMediaTimingFunction functionWithName:kCAMediaTimingFunctionEaseInEaseOut];
            [region.layer addAnimation:zoom forKey:@"linkZoom"];
        }
        region.layer.sublayerTransform = target;
    }
    [CATransaction commit];
}

static void CGSGuideButton(CGSNativeGlassRegion *region, NSGlassEffectView *glass,
                           BOOL hover, BOOL pressed) API_AVAILABLE(macos(26.0)) {
    // Original 132 by 48 CSS coordinate space, at 0%, 33% and 66%.
    static const int route[12][6] = {
        {0, -40, 0, 16, 12, 64},
        {92, 8, 80, -10, 72, -48},
        {-12, -12, 20, 12, 12, 4},
        {80, -12, 76, -12, 112, -8},
        {12, -4, 84, 28, 40, -32},
        {56, 16, 28, -16, 76, -56},
        {8, 28, 8, 28, 20, -60},
        {28, -4, 32, -4, 56, -20},
        {20, -12, 20, -12, 80, -8},
        {64, 16, 68, 20, 100, 28},
        {4, 4, 4, 4, 68, 20},
        {52, 4, 56, 0, 60, -32}
    };
    static const unsigned inks[] = {0xffe81a,0xffa31a,0x1a23ff,0x1a23ff,0xe21bda,0xe21bda,
                                    0xffa31a,0xffa31a,0xffe81a,0xffe81a,0xffa31a,0xffa31a};
    CALayer *face = glass.contentView.layer;
    CGFloat w = NSWidth(region.bounds), h = NSHeight(region.bounds);
    glass.cornerRadius = h/2.;
    glass.tintColor = [CGSLinkColor(0xffdc39) colorWithAlphaComponent:.78];
    face.cornerRadius = h/2.;
    face.masksToBounds = YES;
    // AppKit clips an exterior shadow at this NSView's rectangular bounds.
    // Keep the highlight inside the capsule and clip the entire composite,
    // including the system's backdrop as well as the animated colors.
    region.layer.shadowOpacity = 0.;
    region.layer.cornerRadius = h/2.;
    region.layer.masksToBounds = YES;
    face.borderColor = [CGSLinkColor(0xffea88) colorWithAlphaComponent:pressed ? .32 : hover ? .78 : .54].CGColor;
    face.borderWidth = 1.;
    region.label.textColor = NSColor.whiteColor;
    if (!face.sublayers.count) {
        for (int i=0; i<12; i++) {
            CAGradientLayer *orb = [CAGradientLayer layer];
            NSColor *ink = CGSLinkColor(inks[i]);
            orb.type = kCAGradientLayerRadial;
            orb.startPoint = CGPointMake(.5,.5);
            orb.endPoint = CGPointMake(1,1);
            orb.colors = @[(id)ink.CGColor,(id)[ink colorWithAlphaComponent:0].CGColor];
            [face insertSublayer:orb atIndex:0];
        }
    }
    if (face.sublayers.count != 12) return;
    for (int i=0; i<12; i++) {
        CALayer *orb = face.sublayers[11-i];
        orb.bounds = CGRectMake(0,0,w*.57,h*1.65);
        NSMutableArray *positions = [NSMutableArray array];
        for (int j=0; j<4; j++) {
            int k = 2*(j%3);
            [positions addObject:[NSValue valueWithPoint:NSMakePoint(
                w*(route[i][k]+20)/132., h*(route[i][k+1]+20)/48.)]];
        }
        orb.position = [positions[0] pointValue];
        if (NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion) {
            [orb removeAnimationForKey:@"orbit"];
            continue;
        }
        if (![orb animationForKey:@"orbit"] || !CGSizeEqualToSize(orb.superlayer.bounds.size,
                CGSizeMake([[orb valueForKey:@"guideWidth"] doubleValue],[[orb valueForKey:@"guideHeight"] doubleValue]))) {
            CAKeyframeAnimation *move = [CAKeyframeAnimation animationWithKeyPath:@"position"];
            move.values = positions;
            move.duration = 7.;
            move.repeatCount = HUGE_VALF;
            [orb addAnimation:move forKey:@"orbit"];
            [orb setValue:@(w) forKey:@"guideWidth"];
            [orb setValue:@(h) forKey:@"guideHeight"];
        }
        float speed = hover ? 5. : 1.;
        if (orb.speed != speed) {
            CFTimeInterval now = CACurrentMediaTime();
            CFTimeInterval local = [orb convertTime:now fromLayer:nil];
            orb.beginTime = [face convertTime:now fromLayer:nil];
            orb.timeOffset = local;
            orb.speed = speed;
        }
    }
}

// Both Studio packaging modes place the startup SwiftUI renderer alongside
// this bridge. Resolve it relative to this binary (also works in source runs
// pointed at the built libraries), without changing other glass controls.
typedef void *(*CGSCreateGuideInk)(int32_t, int32_t, void *);
static CGSCreateGuideInk CGSGuideInkFactory(void) {
    static CGSCreateGuideInk create;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        Dl_info info = {};
        if (!dladdr((const void *)&CGSGuideInkFactory, &info) || !info.dli_fname) return;
        NSString *bridge = [NSFileManager.defaultManager stringWithFileSystemRepresentation:info.dli_fname
            length:strlen(info.dli_fname)];
        NSString *path = [bridge.stringByDeletingLastPathComponent
            stringByAppendingPathComponent:@"libCellGenesisGrowingGlass.dylib"];
        void *library = dlopen(path.fileSystemRepresentation, RTLD_LAZY | RTLD_LOCAL);
        if (library) create = (CGSCreateGuideInk)dlsym(library, "CGSCreateGuideInkView");
    });
    return create;
}

static void CGSClearGuideMark(CGSNativeGlassRegion *region) {
    [region.guideInk removeFromSuperview];
    region.guideInk = nil;
    region.guideStep = nil;
    region.guideContours = nil;
}

static BOOL CGSGuideMark(CGSNativeGlassRegion *region, NSDictionary *config, BOOL ring) {
    region.glass.hidden = YES;
    region.label.hidden = YES;
    region.symbol.hidden = YES;
    region.layer.shadowOpacity = 0;
    NSString *step = config[@"step"] ?: config[@"text"] ?: @"";
    NSArray *contours = config[@"contours"];
    if (region.guideInk && [region.guideStep isEqualToString:step] &&
        (ring || [region.guideContours isEqualToArray:contours])) return YES;
    CGSClearGuideMark(region);
    CGSCreateGuideInk create = CGSGuideInkFactory();
    if (!create) return NO;
    NSView *ink = (__bridge_transfer NSView *)create(ring, ![config[@"completed"] boolValue],
        (__bridge void *)contours);
    if (!ink) return NO;
    ink.frame = region.bounds;
    [region addSubview:ink];
    region.guideInk = ink;
    region.guideStep = step;
    region.guideContours = contours;
    return YES;
}

// Glass views are decorative siblings below their Qt host.  AppKit normally
// includes NSVisualEffectView and its children in hit testing, which can make
// an OpenGL/Vispy canvas behind a large overlay stop receiving mouse drags.
// Keep the material visible but never let it become an input target.
@interface CGSPassThroughVisualEffectView : NSVisualEffectView
@end

@implementation CGSPassThroughVisualEffectView
- (NSView *)hitTest:(NSPoint)point {
    (void)point;
    return nil;
}
- (BOOL)acceptsFirstResponder {
    return NO;
}
@end

// A startup wordmark needs material only inside its glyphs. maskImage is the
// public AppKit API for clipping the backdrop material; it deliberately does
// not clip subviews, so the optional NSGlassEffectView gets its own alpha mask.
@interface CGSGlyphVisualEffectView : CGSPassThroughVisualEffectView
@property(nonatomic, strong) NSImage *glyphImage;
@property(nonatomic, strong) CALayer *glyphGlassMask;
- (void)synchronizeGlyphMask;
@end

@implementation CGSGlyphVisualEffectView
- (void)synchronizeGlyphMask {
    if (self.glyphImage == nil || NSIsEmptyRect(self.bounds)) return;
    NSImage *materialMask = [self.glyphImage copy];
    materialMask.size = self.bounds.size;
    self.maskImage = materialMask;
    if (self.glyphGlassMask != nil) {
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        self.glyphGlassMask.frame = self.bounds;
        self.glyphGlassMask.contentsScale = self.window.backingScaleFactor ?: 1.0;
        [CATransaction commit];
    }
}
- (void)setFrameSize:(NSSize)newSize {
    [super setFrameSize:newSize];
    [self synchronizeGlyphMask];
}
- (void)viewDidMoveToWindow {
    [super viewDidMoveToWindow];
    [self synchronizeGlyphMask];
}
@end

@interface CGSGlassAttachment : NSObject
@property(nonatomic, weak) NSView *host;
@property(nonatomic, strong) NSView *effect;
@property(nonatomic) CGFloat materialAlpha;
@property(nonatomic) BOOL clipsToVisibleRect;
@property(nonatomic) BOOL tooltipSurface;
@property(nonatomic) NSRect lastVisibleRect;
@property(nonatomic) NSRect lastHostBounds;
@property(nonatomic) BOOL hasVisibleRect;
- (void)synchronizeFrame;
- (void)synchronizeClipping;
- (BOOL)isStackedDirectlyBelowHost;
- (void)hostFrameDidChange:(NSNotification *)notification;
@end

@implementation CGSGlassAttachment

- (void)synchronizeFrame {
    NSView *host = self.host;
    NSView *effect = self.effect;
    NSView *parent = host.superview;
    if (host == nil || effect == nil || parent == nil) {
        return;
    }

    // Qt inserts the Vispy canvas after these overlays are first installed.
    // That can leave the canvas above the effect even though the Qt host is
    // still above both. Reinsert the effect immediately below its own host on
    // every sync so the material sees the canvas instead of sitting behind it.
    NSInteger hostIndex = [parent.subviews indexOfObjectIdenticalTo:host];
    NSInteger effectIndex = [parent.subviews indexOfObjectIdenticalTo:effect];
    BOOL orderIsStale =
        effect.superview != parent ||
        hostIndex == NSNotFound ||
        effectIndex == NSNotFound ||
        effectIndex + 1 != hostIndex;
    if (orderIsStale) {
        [effect removeFromSuperviewWithoutNeedingDisplay];
        [parent addSubview:effect positioned:NSWindowBelow relativeTo:host];
    }
    if (!NSEqualRects(effect.frame, host.frame)) {
        effect.frame = host.frame;
    }
    if (effect.hidden != host.hidden) {
        effect.hidden = host.hidden;
    }
    effect.alphaValue = self.materialAlpha * host.alphaValue;
    [self synchronizeClipping];
}

- (void)synchronizeClipping {
    NSView *host = self.host;
    if (!self.clipsToVisibleRect || host == nil || self.effect == nil) return;
    NSRect visible = NSIntersectionRect(host.bounds, host.visibleRect);
    // Native siblings do not inherit Qt's clipping of the host itself. A
    // scrolled or collapsed panel must not leave its blur across nearby UI.
    if (NSIsEmptyRect(visible)) self.effect.hidden = YES;
    if (self.hasVisibleRect && NSEqualRects(visible, self.lastVisibleRect) &&
        NSEqualRects(host.bounds, self.lastHostBounds)) return;
    self.lastVisibleRect = visible;
    self.lastHostBounds = host.bounds;
    self.hasVisibleRect = YES;
    NSVisualEffectView *effect = (NSVisualEffectView *)self.effect;
    BOOL clipped = !NSEqualRects(visible, host.bounds);
    NSRect localVisible = NSOffsetRect(visible, -host.bounds.origin.x, -host.bounds.origin.y);
    if (host.flipped != effect.flipped) {
        localVisible.origin.y = host.bounds.size.height - NSMaxY(localVisible);
    }
    NSImage *mask = nil;
    if ((clipped || self.tooltipSurface) && !NSIsEmptyRect(host.bounds)) {
        mask = [[NSImage alloc] initWithSize:host.bounds.size];
        [mask lockFocus];
        [NSColor.whiteColor setFill];
        if (self.tooltipSurface) {
            // Behind-window blur is sampled by the window server. A corner
            // radius on the layer alone does not cut its rectangular sample.
            NSRectClip(localVisible);
            NSRect bounds = NSMakeRect(0., 0., NSWidth(host.bounds), NSHeight(host.bounds));
            CGFloat r = fmin(NSWidth(bounds), NSHeight(bounds)) / 2.;
            [[NSBezierPath bezierPathWithRoundedRect:bounds xRadius:r yRadius:r] fill];
            effect.layer.cornerRadius = r;
        } else {
            NSRectFill(localVisible);
        }
        [mask unlockFocus];
    }
    effect.maskImage = mask;
    if (@available(macOS 26.0, *)) {
        for (NSView *child in effect.subviews) {
            if (![child isKindOfClass:NSGlassEffectView.class]) continue;
            if (self.tooltipSurface) {
                ((NSGlassEffectView *)child).cornerRadius = effect.layer.cornerRadius;
            }
            // maskImage clips the vibrancy sampler, not its glass subview.
            // Give the latter the same public Core Animation shape mask.
            if (clipped) {
                CAShapeLayer *glassMask = [CAShapeLayer layer];
                glassMask.frame = child.bounds;
                CGPathRef path = CGPathCreateWithRect(NSRectToCGRect(localVisible), NULL);
                glassMask.path = path;
                CGPathRelease(path);
                child.layer.mask = glassMask;
            } else {
                child.layer.mask = nil;
            }
        }
    }
}

- (BOOL)isStackedDirectlyBelowHost {
    NSView *host = self.host;
    NSView *effect = self.effect;
    NSView *parent = host.superview;
    if (host == nil || effect == nil || parent == nil || effect.superview != parent) {
        return NO;
    }
    NSInteger hostIndex = [parent.subviews indexOfObjectIdenticalTo:host];
    NSInteger effectIndex = [parent.subviews indexOfObjectIdenticalTo:effect];
    return hostIndex != NSNotFound && effectIndex != NSNotFound && effectIndex + 1 == hostIndex;
}

- (void)hostFrameDidChange:(NSNotification *)notification {
    (void)notification;
    [self synchronizeFrame];
}

- (void)dealloc {
    [[NSNotificationCenter defaultCenter] removeObserver:self];
    [_effect removeFromSuperview];
}

@end

static CGFloat CGSClampUnit(double value) {
    return (CGFloat)fmax(0.0, fmin(1.0, value));
}

static NSColor *CGSGlassTint(double red,
                             double green,
                             double blue,
                             double alpha) {
    return [NSColor colorWithSRGBRed:CGSClampUnit(red)
                               green:CGSClampUnit(green)
                                blue:CGSClampUnit(blue)
                               alpha:CGSClampUnit(alpha)];
}

__attribute__((visibility("default")))
int CGSGlassBridgeVersion(void) {
    return 10;
}

__attribute__((visibility("default")))
int CGSSystemUsesDarkAppearance(void) {
    if (![NSThread isMainThread]) return -1;
    @autoreleasepool {
        NSAppearance *appearance = NSApp.effectiveAppearance;
        if (appearance == nil) appearance = [NSAppearance appearanceNamed:NSAppearanceNameAqua];
        NSAppearanceName match = [appearance bestMatchFromAppearancesWithNames:@[
            NSAppearanceNameAqua,
            NSAppearanceNameDarkAqua
        ]];
        return [match isEqualToString:NSAppearanceNameDarkAqua] ? 1 : 0;
    }
}

static const char *CGSUTF8(NSString *value) {
    return value == nil ? "(nil)" : value.UTF8String;
}

static NSInteger CGSSubviewIndex(NSView *parent, NSView *child) {
    if (parent == nil || child == nil) return NSNotFound;
    return [parent.subviews indexOfObjectIdenticalTo:child];
}

static void CGSDumpViewLine(const char *role, NSView *view) {
    if (view == nil) {
        fprintf(stderr, "[glass-diagnostic] %s=(nil)\n", role);
        return;
    }
    CALayer *layer = view.layer;
    fprintf(
        stderr,
        "[glass-diagnostic] %s ptr=%p class=%s frame=%s bounds=%s hidden=%d "
        "alpha=%.3f opaque=%d wantsLayer=%d layer=%p layerOpacity=%.3f "
        "masks=%d super=%p window=%p\n",
        role,
        view,
        CGSUTF8(NSStringFromClass(view.class)),
        CGSUTF8(NSStringFromRect(view.frame)),
        CGSUTF8(NSStringFromRect(view.bounds)),
        view.hidden,
        view.alphaValue,
        view.opaque,
        view.wantsLayer,
        layer,
        layer == nil ? -1.0 : layer.opacity,
        layer == nil ? -1 : layer.masksToBounds,
        view.superview,
        view.window
    );
    fprintf(
        stderr,
        "[glass-diagnostic] %s layerFilters=%s backgroundFilters=%s "
        "compositingFilter=%s contentsScale=%.3f\n",
        role,
        CGSUTF8(layer.filters.description),
        CGSUTF8(layer.backgroundFilters.description),
        CGSUTF8([layer.compositingFilter description]),
        layer == nil ? -1.0 : layer.contentsScale
    );
}

__attribute__((visibility("default")))
void CGSDumpGlassDiagnostics(void *nativeView, const char *reason) {
    if (nativeView == NULL || ![NSThread isMainThread]) return;
    @autoreleasepool {
        @try {
            NSView *host = (__bridge NSView *)nativeView;
            CGSGlassAttachment *attachment = objc_getAssociatedObject(
                host,
                CGSGlassAttachmentKey
            );
            NSView *effect = attachment.effect;
            NSView *parent = host.superview;
            NSWindow *window = host.window;
            NSScreen *screen = window.screen;
            NSWorkspace *workspace = NSWorkspace.sharedWorkspace;
            fprintf(
                stderr,
                "[glass-diagnostic] BEGIN reason=%s mainThread=%d os=%s "
                "reduceTransparency=%d reduceMotion=%d increaseContrast=%d\n",
                reason == NULL ? "(none)" : reason,
                NSThread.isMainThread,
                CGSUTF8(NSProcessInfo.processInfo.operatingSystemVersionString),
                workspace.accessibilityDisplayShouldReduceTransparency,
                workspace.accessibilityDisplayShouldReduceMotion,
                workspace.accessibilityDisplayShouldIncreaseContrast
            );
            CGSDumpViewLine("host", host);
            CGSDumpViewLine("parent", parent);
            CGSDumpViewLine("effect", effect);
            fprintf(
                stderr,
                "[glass-diagnostic] attachment=%p attachedHost=%p hostMatch=%d "
                "superMatch=%d frameMatch=%d zOrderValid=%d hostIndex=%ld effectIndex=%ld\n",
                attachment,
                attachment.host,
                attachment.host == host,
                effect != nil && effect.superview == parent,
                effect != nil && NSEqualRects(effect.frame, host.frame),
                attachment.isStackedDirectlyBelowHost,
                (long)CGSSubviewIndex(parent, host),
                (long)CGSSubviewIndex(parent, effect)
            );
            if ([effect isKindOfClass:NSVisualEffectView.class]) {
                NSVisualEffectView *blur = (NSVisualEffectView *)effect;
                fprintf(
                    stderr,
                    "[glass-diagnostic] blur material=%ld blendingMode=%ld state=%ld "
                    "emphasized=%d subviews=%ld\n",
                    (long)blur.material,
                    (long)blur.blendingMode,
                    (long)blur.state,
                    blur.emphasized,
                    (long)blur.subviews.count
                );
            }
            NSInteger childIndex = 0;
            for (NSView *child in effect.subviews) {
                char role[64];
                snprintf(role, sizeof(role), "effectChild[%ld]", (long)childIndex++);
                CGSDumpViewLine(role, child);
                if (@available(macOS 26.0, *)) {
                    if ([child isKindOfClass:NSGlassEffectView.class]) {
                        NSGlassEffectView *glass = (NSGlassEffectView *)child;
                        fprintf(
                            stderr,
                            "[glass-diagnostic] glass style=%ld corner=%.3f tint=%s "
                            "content=%p\n",
                            (long)glass.style,
                            glass.cornerRadius,
                            CGSUTF8(glass.tintColor.description),
                            glass.contentView
                        );
                    }
                }
            }
            fprintf(
                stderr,
                "[glass-diagnostic] window=%p number=%ld visible=%d key=%d alpha=%.3f "
                "opaque=%d occlusion=%lu backingScale=%.3f screen=%s maxFPS=%ld\n",
                window,
                (long)window.windowNumber,
                window.visible,
                window.keyWindow,
                window.alphaValue,
                window.opaque,
                (unsigned long)window.occlusionState,
                window.backingScaleFactor,
                CGSUTF8(screen.localizedName),
                (long)screen.maximumFramesPerSecond
            );
            fprintf(stderr, "[glass-diagnostic] parentSubviews=%ld", (long)parent.subviews.count);
            NSInteger index = 0;
            for (NSView *sibling in parent.subviews) {
                fprintf(
                    stderr,
                    " | %ld:%s:%p:hidden=%d:alpha=%.2f",
                    (long)index++,
                    CGSUTF8(NSStringFromClass(sibling.class)),
                    sibling,
                    sibling.hidden,
                    sibling.alphaValue
                );
            }
            fprintf(stderr, "\n[glass-diagnostic] END\n");
            fflush(stderr);
        } @catch (NSException *exception) {
            fprintf(
                stderr,
                "[glass-diagnostic] exception=%s reason=%s\n",
                CGSUTF8(exception.description),
                reason == NULL ? "(none)" : reason
            );
            fflush(stderr);
        }
    }
}

// Qt's palette controls the client area, while AppKit owns the title bar
// and the backing color shown before the first material frame is composited.
__attribute__((visibility("default")))
void CGSSetDialogAppearance(void *nativeView, int dark, double red, double green, double blue) {
    if (nativeView == NULL || ![NSThread isMainThread]) return;
    @autoreleasepool {
        NSView *view = (__bridge NSView *)nativeView;
        NSWindow *window = view.window;
        if (window == nil) return;
        window.appearance = [NSAppearance appearanceNamed:
            dark ? NSAppearanceNameDarkAqua : NSAppearanceNameAqua];
        window.backgroundColor = [NSColor colorWithSRGBRed:red green:green blue:blue alpha:1.0];
    }
}

// Return values are intentionally stable for logging and package validation:
//   2 = macOS 26 NSGlassEffectView (Liquid Glass)
//   1 = legacy NSVisualEffectView fallback
//   0 = installation failed
__attribute__((visibility("default")))
int CGSInstallGlass(void *nativeView,
                    double cornerRadius,
                    double red,
                    double green,
                    double blue,
                    double alpha,
                    int darkAppearance,
                    int clearStyle,
                    int behindWindow) {
    if (nativeView == NULL || ![NSThread isMainThread]) {
        return 0;
    }

    @autoreleasepool {
        @try {
            NSView *host = (__bridge NSView *)nativeView;
            if (![host isKindOfClass:[NSView class]] || host.superview == nil) {
                return 0;
            }

            // Reinstalling is safe and replaces the previous material instead
            // of accumulating native views across repeated progress dialogs.
            objc_setAssociatedObject(
                host,
                CGSGlassAttachmentKey,
                nil,
                OBJC_ASSOCIATION_RETAIN_NONATOMIC
            );

            NSColor *tint = CGSGlassTint(red, green, blue, alpha);
            NSAppearance *requestedAppearance = [NSAppearance appearanceNamed:
                darkAppearance ? NSAppearanceNameDarkAqua : NSAppearanceNameAqua
            ];
            BOOL tooltipSurface = behindWindow == 2;
            CGFloat radius = tooltipSurface ? fmin(NSWidth(host.bounds), NSHeight(host.bounds))/2.
                                           : (CGFloat)fmax(0.0, cornerRadius);
            NSView *effect = nil;
            int materialKind = 0;

            // Within window blending only blurs what sits behind the material
            // inside its own window. That is right for a panel floating over
            // the 3D canvas, and useless for a popup, whose own window has
            // nothing behind it: the material has no image to refract and
            // renders as a flat plate. Popups ask for behind window instead,
            // which is what the system volume and brightness HUDs use.
            NSVisualEffectBlendingMode blending =
                behindWindow ? NSVisualEffectBlendingModeBehindWindow
                             : NSVisualEffectBlendingModeWithinWindow;
            if (behindWindow) {
                NSWindow *window = host.window;
                if (window != nil) {
                    // A decorated NSWindow is opaque and paints its own
                    // background, which would sit between the desktop and the
                    // material and defeat the whole effect.
                    window.opaque = NO;
                    window.backgroundColor = NSColor.clearColor;
                    // The titlebar keeps its own standard material. Making it
                    // transparent as well left the title text with nothing
                    // behind it and it became hard to read.
                }
            }

            if (@available(macOS 26.0, *)) {
                // NSGlassEffectView can report success but remain optically
                // clear above Qt/Vispy OpenGL content. Keep a real
                // within-window vibrancy sampler below it so the material
                // always has a blurred image to refract.
                NSVisualEffectView *blur =
                    [[CGSPassThroughVisualEffectView alloc] initWithFrame:host.frame];
                blur.material = NSVisualEffectMaterialHUDWindow;
                blur.appearance = requestedAppearance;
                blur.blendingMode = blending;
                blur.state = NSVisualEffectStateActive;
                blur.wantsLayer = YES;
                blur.layer.cornerRadius = radius;
                blur.layer.masksToBounds = YES;
                blur.layer.backgroundColor = tint.CGColor;
                if (behindWindow && !tooltipSurface) {
                    // A popup sits under the system titlebar, and rounding the
                    // material's top corners pulled them inward and exposed the
                    // square titlebar behind, which read as a notch at each
                    // side. Meet the titlebar flush and round only the bottom,
                    // where the window itself is rounded.
                    blur.layer.maskedCorners =
                        kCALayerMinXMinYCorner | kCALayerMaxXMinYCorner;
                }

                NSGlassEffectView *glass =
                    [[NSGlassEffectView alloc] initWithFrame:blur.bounds];
                // Clear is the thinner of the two public styles and is what
                // the system HUDs read like. Regular sits closer to an opaque
                // plate, which is why the app's popups looked barely glassy.
                glass.style = clearStyle ? NSGlassEffectViewStyleClear
                                         : NSGlassEffectViewStyleRegular;
                glass.appearance = requestedAppearance;
                glass.wantsLayer = YES;
                // The glass paints its own rounded shape, so a popup asks for
                // square corners and takes its bottom rounding from the blur
                // layer's mask above. Otherwise it would round all four again
                // and put the notch straight back.
                glass.cornerRadius = behindWindow && !tooltipSurface ? 0.0 : radius;
                glass.tintColor = tint;
                // NSGlassEffectView is documented as a container for one
                // content view. Supplying a transparent content plane keeps
                // the material fully active even though Qt paints its labels
                // in the sibling host view above this native effect.
                NSView *content = [[NSView alloc] initWithFrame:glass.bounds];
                content.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
                content.wantsLayer = YES;
                content.layer.backgroundColor = NSColor.clearColor.CGColor;
                glass.contentView = content;
                glass.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
                [blur addSubview:glass];
                effect = blur;
                materialKind = 2;
            } else {
                NSVisualEffectView *vibrancy =
                    [[CGSPassThroughVisualEffectView alloc] initWithFrame:host.frame];
                vibrancy.material = NSVisualEffectMaterialHUDWindow;
                vibrancy.appearance = requestedAppearance;
                vibrancy.blendingMode = blending;
                vibrancy.state = NSVisualEffectStateActive;
                vibrancy.wantsLayer = YES;
                vibrancy.layer.cornerRadius = radius;
                vibrancy.layer.masksToBounds = YES;
                if (behindWindow && !tooltipSurface) {
                    vibrancy.layer.maskedCorners =
                        kCALayerMinXMinYCorner | kCALayerMaxXMinYCorner;
                }
                vibrancy.layer.backgroundColor = tint.CGColor;
                effect = vibrancy;
                materialKind = 1;
            }

            effect.autoresizingMask = NSViewNotSizable;
            [host.superview addSubview:effect
                            positioned:NSWindowBelow
                            relativeTo:host];

            CGSGlassAttachment *attachment = [CGSGlassAttachment new];
            attachment.host = host;
            attachment.effect = effect;
            attachment.materialAlpha = 1.0;
            attachment.clipsToVisibleRect = YES;
            attachment.tooltipSurface = tooltipSurface;
            host.postsFrameChangedNotifications = YES;
            host.postsBoundsChangedNotifications = YES;
            [[NSNotificationCenter defaultCenter]
                addObserver:attachment
                   selector:@selector(hostFrameDidChange:)
                       name:NSViewFrameDidChangeNotification
                     object:host];
            [[NSNotificationCenter defaultCenter]
                addObserver:attachment
                   selector:@selector(hostFrameDidChange:)
                       name:NSViewBoundsDidChangeNotification
                     object:host];
            objc_setAssociatedObject(
                host,
                CGSGlassAttachmentKey,
                attachment,
                OBJC_ASSOCIATION_RETAIN_NONATOMIC
            );
            [attachment synchronizeFrame];
            return materialKind;
        } @catch (NSException *exception) {
            NSLog(@"Cell Genesis native glass installation failed: %@", exception);
            return 0;
        }
    }
}

// Install uncoloured, behind-window material through an alpha-only wordmark.
// This clips public system glass; it does not claim a per-glyph lens model.
// Return values match CGSInstallGlass: 2=glass, 1=material, 0=unavailable.
__attribute__((visibility("default")))
int CGSInstallGlyphGlass(void *nativeView,
                         const char *maskPNGPath,
                         int darkAppearance) {
    if (nativeView == NULL || maskPNGPath == NULL || ![NSThread isMainThread]) {
        return 0;
    }
    @autoreleasepool {
        @try {
            NSView *host = (__bridge NSView *)nativeView;
            if (![host isKindOfClass:[NSView class]] || host.superview == nil ||
                host.window == nil || NSIsEmptyRect(host.bounds)) return 0;
            NSString *path = [NSString stringWithUTF8String:maskPNGPath];
            if (path == nil) return 0;
            NSImage *maskImage = [[NSImage alloc] initWithContentsOfFile:path];
            if (maskImage == nil || !maskImage.isValid) return 0;
            CGImageRef maskPixels = [maskImage CGImageForProposedRect:NULL
                                                            context:nil
                                                              hints:nil];
            if (maskPixels == NULL) return 0;
            CGImageAlphaInfo alphaInfo = CGImageGetAlphaInfo(maskPixels);
            if (alphaInfo == kCGImageAlphaNone ||
                alphaInfo == kCGImageAlphaNoneSkipFirst ||
                alphaInfo == kCGImageAlphaNoneSkipLast) {
                // An opaque grayscale image is not an alpha mask. Refuse it
                // instead of silently installing a rectangular material plate.
                return 0;
            }

            NSAppearance *appearance = [NSAppearance appearanceNamed:
                darkAppearance ? NSAppearanceNameDarkAqua : NSAppearanceNameAqua];
            CGSGlyphVisualEffectView *effect =
                [[CGSGlyphVisualEffectView alloc] initWithFrame:host.frame];
            effect.material = NSVisualEffectMaterialHUDWindow;
            effect.appearance = appearance;
            effect.blendingMode = NSVisualEffectBlendingModeBehindWindow;
            effect.state = NSVisualEffectStateActive;
            effect.wantsLayer = YES;
            effect.layer.backgroundColor = NSColor.clearColor.CGColor;
            effect.glyphImage = maskImage;
            // A wordmark should transmit the real background, not look like
            // opaque HUD lettering. Keep system blur deliberately restrained;
            // Qt supplies neutral rim reflections above this material.
            effect.alphaValue = 0.32;
            int materialKind = 1;
            if (@available(macOS 26.0, *)) {
                NSGlassEffectView *glass =
                    [[NSGlassEffectView alloc] initWithFrame:effect.bounds];
                glass.style = NSGlassEffectViewStyleClear;
                glass.cornerRadius = 0.0;
                glass.tintColor = nil;
                glass.appearance = appearance;
                glass.wantsLayer = YES;
                glass.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
                NSView *content = [[NSView alloc] initWithFrame:glass.bounds];
                content.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
                content.wantsLayer = YES;
                content.layer.backgroundColor = NSColor.clearColor.CGColor;
                glass.contentView = content;
                CALayer *glassMask = [CALayer layer];
                glassMask.contents = (__bridge id)maskPixels;
                glassMask.contentsGravity = kCAGravityResize;
                glassMask.frame = glass.bounds;
                glass.layer.mask = glassMask;
                effect.glyphGlassMask = glassMask;
                [effect addSubview:glass];
                materialKind = 2;
            }
            [effect synchronizeGlyphMask];

            // Only this startup host changes its window; normal panels retain
            // the existing CGSInstallGlass behaviour and appearance.
            host.window.opaque = NO;
            host.window.backgroundColor = NSColor.clearColor;
            objc_setAssociatedObject(host, CGSGlassAttachmentKey, nil,
                                     OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            effect.autoresizingMask = NSViewNotSizable;
            [host.superview addSubview:effect
                            positioned:NSWindowBelow
                            relativeTo:host];
            CGSGlassAttachment *attachment = [CGSGlassAttachment new];
            attachment.host = host;
            attachment.effect = effect;
            attachment.materialAlpha = 0.32;
            host.postsFrameChangedNotifications = YES;
            [[NSNotificationCenter defaultCenter]
                addObserver:attachment
                   selector:@selector(hostFrameDidChange:)
                       name:NSViewFrameDidChangeNotification
                     object:host];
            objc_setAssociatedObject(host, CGSGlassAttachmentKey, attachment,
                                     OBJC_ASSOCIATION_RETAIN_NONATOMIC);
            [attachment synchronizeFrame];
            return materialKind;
        } @catch (NSException *exception) {
            NSLog(@"Cell Genesis glyph glass installation failed: %@", exception);
            return 0;
        }
    }
}

// Fade only the material. Text and controls are painted by the host above it.
__attribute__((visibility("default")))
void CGSSetGlassOpacity(void *nativeView, double opacity) {
    if (nativeView == NULL || ![NSThread isMainThread]) return;
    NSView *host = (__bridge NSView *)nativeView;
    CGSGlassAttachment *attachment = objc_getAssociatedObject(host, CGSGlassAttachmentKey);
    attachment.materialAlpha = fmin(1.0, fmax(0.0, opacity));
    [attachment synchronizeFrame];
}

__attribute__((visibility("default")))
void CGSRemoveGlass(void *nativeView) {
    if (nativeView == NULL || ![NSThread isMainThread]) {
        return;
    }

    @autoreleasepool {
        @try {
            NSView *host = (__bridge NSView *)nativeView;
            if (![host isKindOfClass:[NSView class]]) {
                return;
            }
            objc_setAssociatedObject(
                host,
                CGSGlassAttachmentKey,
                nil,
                OBJC_ASSOCIATION_RETAIN_NONATOMIC
            );
        } @catch (NSException *exception) {
            NSLog(@"Cell Genesis native glass removal failed: %@", exception);
        }
    }
}

__attribute__((visibility("default")))
int CGSSynchronizeGlass(void *nativeView) {
    if (nativeView == NULL || ![NSThread isMainThread]) {
        return 0;
    }
    @autoreleasepool {
        @try {
            NSView *host = (__bridge NSView *)nativeView;
            CGSGlassAttachment *attachment = objc_getAssociatedObject(
                host,
                CGSGlassAttachmentKey
            );
            if (attachment == nil || attachment.effect == nil) {
                return 0;
            }
            [attachment synchronizeFrame];
            return attachment.isStackedDirectlyBelowHost ? 1 : 0;
        } @catch (NSException *exception) {
            NSLog(@"Cell Genesis native glass sync failed: %@", exception);
            return 0;
        }
    }
}

// Optional ABI 10 extension. A missing extension means plain controls, never
// synthetic refraction. The caller owns exactly one retained region pointer.
__attribute__((visibility("default")))
void *CGSCreateGlassRegion(void *nativeView) {
    if (nativeView == NULL || !NSThread.isMainThread) return NULL;
    @autoreleasepool {
        @try {
            if (@available(macOS 26.0, *)) {
                NSView *host = (__bridge NSView *)nativeView;
                if (![host isKindOfClass:NSView.class] || host.window.contentView == nil) return NULL;
                CGSNativeGlassRegion *region = [[CGSNativeGlassRegion alloc] initWithFrame:NSZeroRect];
                region.coordinateHost = host;
                region.stackingPriority = 2;
                region.wantsLayer = YES;
                NSGlassEffectView *glass = [[NSGlassEffectView alloc] initWithFrame:NSZeroRect];
                glass.style = NSGlassEffectViewStyleClear;
                glass.wantsLayer = YES;
                NSView *content = [[NSView alloc] initWithFrame:NSZeroRect];
                content.wantsLayer = YES;
                content.layer.backgroundColor = NSColor.clearColor.CGColor;
                glass.contentView = content;
                region.glass = glass;
                [region addSubview:glass];
                region.label = [NSTextField labelWithString:@""];
                region.label.alignment = NSTextAlignmentCenter;
                region.label.lineBreakMode = NSLineBreakByTruncatingTail;
                region.label.selectable = NO;
                region.symbol = [[NSImageView alloc] initWithFrame:NSZeroRect];
                region.symbol.imageScaling = NSImageScaleProportionallyUpOrDown;
                [region addSubview:region.symbol];
                [region addSubview:region.label];
                region.hidden = YES;
                [CGSRegionPlaneForHost(host) addSubview:region];
                return (__bridge_retained void *)region;
            }
        } @catch (NSException *exception) {
            NSLog(@"Cell Universe native region creation failed: %@", exception);
        }
        return NULL;
    }
}

// Use the actual AppKit text cell for both layout requests and painting.
// Qt font metrics do not include NSTextField's intrinsic text-cell padding.
static CGFloat CGSGlassButtonFontSize(double requested) {
    return fmax(9., fmin(18., requested > 0. && isfinite(requested) ? requested : 13.));
}

static void CGSConfigureGlassButtonLabel(NSTextField *label, NSString *text, double fontSize) {
    label.stringValue = text;
    label.font = [NSFont systemFontOfSize:CGSGlassButtonFontSize(fontSize) weight:NSFontWeightSemibold];
    label.alignment = NSTextAlignmentCenter;
    label.maximumNumberOfLines = 1;
    label.cell.wraps = NO;
    label.cell.scrollable = NO;
    label.usesSingleLineMode = YES;
    label.lineBreakMode = NSLineBreakByClipping;
}

static CGFloat CGSGlassButtonTextX(BOOL hasSymbol) { return hasSymbol ? 38. : 10.; }
static CGFloat CGSGlassButtonRightPadding(void) { return 10.; }

__attribute__((visibility("default")))
double CGSMeasureGlassButtonWidth(const char *utf8Text, const char *utf8Symbol, double fontSize) {
    if (utf8Text == NULL || !NSThread.isMainThread) return 0.;
    @autoreleasepool {
        @try {
            NSString *text = [NSString stringWithUTF8String:utf8Text];
            NSString *symbol = utf8Symbol == NULL ? @"" : [NSString stringWithUTF8String:utf8Symbol];
            if (text == nil || symbol == nil) return 0.;
            BOOL hasSymbol = symbol.length && [NSImage imageWithSystemSymbolName:symbol accessibilityDescription:nil] != nil;
            if (!text.length) return hasSymbol ? 36. : 28.;
            NSTextField *label = [NSTextField labelWithString:text];
            CGSConfigureGlassButtonLabel(label, text, fontSize);
            // cellSize includes the native left/right text inset. Round up and
            // leave one point for fractional glyph bounds on Retina displays.
            return CGSGlassButtonTextX(hasSymbol) + ceil(label.cell.cellSize.width) + 1.
                + CGSGlassButtonRightPadding();
        } @catch (NSException *exception) {
            return 0.;
        }
    }
}

__attribute__((visibility("default")))
int CGSUpdateGlassRegion(void *pointer, double x, double y, double width, double height,
                         const char *jsonConfig) {
    if (pointer == NULL || jsonConfig == NULL || !NSThread.isMainThread) return 0;
    @autoreleasepool {
        @try {
            if (@available(macOS 26.0, *)) {
                CGSNativeGlassRegion *region = (__bridge CGSNativeGlassRegion *)pointer;
                NSView *host = region.coordinateHost;
                NSView *parent = CGSRegionPlaneForHost(host);
                if (host == nil || parent == nil) { region.hidden = YES; CGSClearGuideMark(region); return 0; }
                NSData *data = [[NSString stringWithUTF8String:jsonConfig] dataUsingEncoding:NSUTF8StringEncoding];
                NSDictionary *config = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
                if (![config isKindOfClass:NSDictionary.class]) return 0;
                BOOL visible = [config[@"visible"] boolValue] && width > 0 && height > 0;
                if (!visible) {
                    region.hidden = YES;
                    if (region.runCube) CGSRunLoader(region, NO);
                    if (region.guideInk) CGSClearGuideMark(region);
                    return 2;
                }
                NSRect local = NSMakeRect(x, host.flipped ? y : host.bounds.size.height-y-height, width, height);
                NSRect frame = [host convertRect:local toView:parent];
                [CATransaction begin];
                [CATransaction setDisableActions:YES];
                region.frame = frame;
                BOOL configGlow = [config[@"role"] isEqualToString:@"config_glow"];
                NSRect glassFrame = region.bounds;
                if (configGlow) glassFrame = NSMakeRect(24.,region.isFlipped ? 22. : 34.,fmax(1.,width-48.),fmax(1.,height-56.));
                if (!NSEqualRects(region.glass.frame,glassFrame)) region.glass.frame = glassFrame;
                [CATransaction commit];
                if (region.superview != parent) {
                    [region removeFromSuperviewWithoutNeedingDisplay];
                    [parent addSubview:region positioned:NSWindowAbove relativeTo:nil];
                    region.stackingPriority = 2;
                }
                region.hidden = NO;
                NSArray *clip = config[@"clip"];
                if ([clip isKindOfClass:NSArray.class] && clip.count == 4) {
                    NSRect visibleRect = NSMakeRect([clip[0] doubleValue], [clip[1] doubleValue],
                        [clip[2] doubleValue], [clip[3] doubleValue]);
                    if (!NSEqualRects(visibleRect, region.bounds)) {
                        CAShapeLayer *mask = [CAShapeLayer layer];
                        mask.frame = region.bounds;
                        CGPathRef path = CGPathCreateWithRect(NSRectToCGRect(visibleRect), NULL);
                        mask.path = path;
                        CGPathRelease(path);
                        region.layer.mask = mask;
                    } else {
                        region.layer.mask = nil;
                    }
                }
                // Qt supplies interpolated values. Do not start implicit AppKit
                // animations for every sample or repeatedly resize the refracting face.
                if (configGlow) { [CATransaction begin]; [CATransaction setDisableActions:YES]; }
                BOOL dark = [config[@"dark"] boolValue];
                BOOL hovered = [config[@"hovered"] boolValue];
                BOOL active = [config[@"active"] boolValue];
                BOOL pressed = [config[@"pressed"] boolValue];
                BOOL enabled = config[@"enabled"] == nil || [config[@"enabled"] boolValue];
                NSColor *accent = [NSColor colorWithSRGBRed:[config[@"red"] doubleValue]
                    green:[config[@"green"] doubleValue] blue:[config[@"blue"] doubleValue] alpha:1];
                NSGlassEffectView *glass = (NSGlassEffectView *)region.glass;
                glass.appearance = [NSAppearance appearanceNamed:dark ? NSAppearanceNameDarkAqua : NSAppearanceNameAqua];
                if (!configGlow) glass.cornerRadius = fmin(width,height)/2.;
                if (!configGlow) glass.tintColor = [accent colorWithAlphaComponent:pressed ? .25 : hovered ? .18 : active ? .12 : .045];
                region.layer.shadowColor = accent.CGColor;
                region.layer.shadowRadius = hovered ? 13. : 7.;
                region.layer.shadowOffset = CGSizeMake(0, 0);
                region.layer.shadowOpacity = hovered ? .42 : active ? .19 : 0.;
                NSString *text = config[@"text"] ?: @"";
                NSString *name = config[@"symbol"] ?: @"";
                NSString *role = config[@"role"] ?: @"control";
                BOOL syncToolbar = [role isEqualToString:@"sync_toolbar"];
                BOOL syncButton = [role isEqualToString:@"sync_button"];
                BOOL runningButton = syncButton && [config[@"runLoader"] boolValue];
                BOOL viewerButton = [role isEqualToString:@"viewer_button"];
                BOOL syncSplitter = [role isEqualToString:@"sync_splitter"];
                BOOL syncLabel = [role isEqualToString:@"sync_label"];
                BOOL syncInput = [role isEqualToString:@"sync_input"];
                BOOL navigation = [role isEqualToString:@"navigation"];
                BOOL memoryDetails = [role isEqualToString:@"memory_details"];
                BOOL memoryOrb = [role isEqualToString:@"memory_orb"];
                BOOL timelineTrack = [role isEqualToString:@"timeline_track"];
                BOOL timelineHandle = [role isEqualToString:@"timeline_handle"];
                BOOL sequenceButton = [role isEqualToString:@"sequence_button"];
                BOOL annotation = [role isEqualToString:@"annotation_available"];
                BOOL tooltip = [role isEqualToString:@"tooltip"] || memoryDetails;
                // Qt paint/raise order does not order this separate AppKit
                // decoration plane. Keep dividers below floating backgrounds,
                // and both below controls, independent of creation order.
                NSInteger stackingPriority = [role hasPrefix:@"guide_"] ? 3 : syncSplitter ? 0 : syncToolbar ? 1 : 2;
                if (region.stackingPriority != stackingPriority) {
                    region.stackingPriority = stackingPriority;
                    NSView *next = nil;
                    for (CGSNativeGlassRegion *sibling in parent.subviews) {
                        if (sibling != region && sibling.stackingPriority > stackingPriority) {
                            next = sibling;
                            break;
                        }
                    }
                    [parent addSubview:region positioned:next ? NSWindowBelow : NSWindowAbove relativeTo:next];
                }
                if ([role hasPrefix:@"guide_"])
                    return CGSGuideMark(region, config, [role isEqualToString:@"guide_ring"]) ? 2 : 0;
                if (memoryDetails) glass.cornerRadius = 18.;
                CGSGlassAttachment *tooltipBackdrop = [role isEqualToString:@"tooltip"] ?
                    objc_getAssociatedObject(host, CGSGlassAttachmentKey) : nil;
                // A QTipLabel already owns the behind-window material. This
                // foreground region supplies its text without a second plate.
                glass.hidden = syncToolbar || syncLabel || tooltipBackdrop.tooltipSurface ||
                    (navigation && !(hovered || active || pressed));
                region.label.hidden = syncToolbar;
                if (syncToolbar) {
                    // The review toolbar floats over the live OpenGL views.
                    // Sample this window, not the desktop, using AppKit's
                    // compositor; never capture or CPU-blur the 3D canvas.
                    if (region.frosted == nil) {
                        region.frosted = [[CGSPassThroughVisualEffectView alloc] initWithFrame:region.bounds];
                        region.frosted.material = NSVisualEffectMaterialHUDWindow;
                        region.frosted.blendingMode = NSVisualEffectBlendingModeWithinWindow;
                        region.frosted.state = NSVisualEffectStateActive;
                        region.frosted.wantsLayer = YES;
                        region.frosted.layer.masksToBounds = YES;
                        [region addSubview:region.frosted positioned:NSWindowBelow relativeTo:nil];
                    }
                    region.frosted.frame = region.bounds;
                    region.frosted.appearance = glass.appearance;
                    region.frosted.layer.cornerRadius = fmin(20., height / 2.);
                    region.frosted.layer.borderWidth = .65;
                    region.frosted.layer.borderColor = [NSColor colorWithWhite:dark ? 1. : 0. alpha:dark ? .15 : .10].CGColor;
                    region.layer.shadowColor = NSColor.blackColor.CGColor;
                    region.layer.shadowRadius = 12.;
                    region.layer.shadowOffset = CGSizeMake(0., -3.);
                    region.layer.shadowOpacity = .16;
                }
                region.frosted.hidden = !syncToolbar;
                region.alphaValue = enabled || runningButton ? 1. : .45;
                NSImage *image = name.length ? [NSImage imageWithSystemSymbolName:name accessibilityDescription:nil] : nil;
                if ((syncButton || viewerButton) && image != nil) {
                    // Semantic action colors are supplied by the review UI.
                    // Give their symbols enough weight and contrast to remain
                    // legible over the changing microscopy image.
                    image = [image imageWithSymbolConfiguration:
                        [NSImageSymbolConfiguration configurationWithPointSize:20. weight:NSFontWeightSemibold]];
                    image.template = YES;
                }
                region.symbol.image = image;
                region.symbol.contentTintColor = syncButton || viewerButton
                    ? [accent blendedColorWithFraction:dark ? .15 : .28 ofColor:dark ? NSColor.whiteColor : NSColor.blackColor]
                    : accent;
                region.symbol.hidden = image == nil;
                region.label.stringValue = text;
                region.label.textColor = dark ? NSColor.whiteColor : [NSColor colorWithSRGBRed:.08 green:.11 blue:.17 alpha:1];
                region.label.font = [NSFont systemFontOfSize:memoryDetails ? 12. : memoryOrb ? 15. : 13.
                    weight:memoryDetails ? NSFontWeightRegular : (active || !navigation) ? NSFontWeightSemibold : NSFontWeightRegular];
                if (timelineHandle) {
                    CGFloat fontSize = fmax(10., fmin(height - 8., [config[@"fontSize"] doubleValue]));
                    region.label.font = [NSFont systemFontOfSize:fontSize weight:NSFontWeightSemibold];
                }
                region.label.alignment = memoryDetails || navigation ? NSTextAlignmentLeft : NSTextAlignmentCenter;
                BOOL wrapText = tooltip || (syncLabel && [config[@"wrap"] boolValue]);
                region.label.maximumNumberOfLines = wrapText ? 0 : 1;
                region.label.cell.wraps = wrapText;
                region.label.usesSingleLineMode = !wrapText;
                region.label.lineBreakMode = wrapText ? NSLineBreakByWordWrapping : NSLineBreakByTruncatingTail;
                BOOL labeledSymbol = image != nil && text.length > 0;
                CGFloat iconSize = syncButton || viewerButton ? fmin(20., fmin(width-8., height-8.))
                    : navigation ? 16. : labeledSymbol ? 18. : fmin(23.,height-10.);
                CGFloat iconX = labeledSymbol ? 10. : (width-iconSize)/2.;
                if (navigation && labeledSymbol) iconX = 9.;
                region.symbol.frame = NSMakeRect(iconX,(height-iconSize)/2.,iconSize,iconSize);
                CGFloat textX = syncButton ? CGSGlassButtonTextX(labeledSymbol) : labeledSymbol ? 35. : 5.;
                // NSTextField adds two points before its first glyph.
                if (navigation && labeledSymbol) textX = iconX + iconSize + 6. - 2.;
                region.label.frame = NSMakeRect(textX,(height-18.)/2.,fmax(0.,width-textX-5.),18.);
                if (navigation) {
                    region.label.cell.scrollable = NO;
                    region.label.lineBreakMode = NSLineBreakByClipping;
                    if (ceil(region.label.cell.cellSize.width) > region.label.frame.size.width) {
                        region.label.hidden = YES;
                        region.symbol.frame = NSMakeRect((width-iconSize)/2., (height-iconSize)/2., iconSize, iconSize);
                    }
                }
                if (syncButton || viewerButton || syncInput) {
                    // Clear glass carries a brighter rim and restrained
                    // accent, distinct from the diffuse toolbar material.
                    glass.style = NSGlassEffectViewStyleClear;
                    glass.cornerRadius = fmin(12., height / 2.);
                    glass.tintColor = [accent colorWithAlphaComponent:pressed ? .28 : active ? .18 : hovered ? .12 : .045];
                    region.layer.shadowColor = NSColor.blackColor.CGColor;
                    region.layer.shadowRadius = hovered ? 9. : 5.;
                    region.layer.shadowOffset = CGSizeMake(0., -2.);
                    region.layer.shadowOpacity = pressed ? .08 : .22;
                    CGFloat requestedFont = config[@"fontSize"] == nil ? 12. : [config[@"fontSize"] doubleValue];
                    CGFloat fontSize = fmax(9., fmin(fmin(18., height-8.), requestedFont));
                    region.label.font = [NSFont systemFontOfSize:fontSize weight:NSFontWeightSemibold];
                    CGFloat textHeight = fmin(height, fmax(18., fontSize+6.));
                    region.label.frame = NSMakeRect(textX, (height-textHeight)/2.,
                        fmax(0., width-textX-5.), textHeight);
                }
                if (syncButton) {
                    CGSConfigureGlassButtonLabel(region.label, text,
                        config[@"fontSize"] == nil ? 13. : [config[@"fontSize"] doubleValue]);
                    CGFloat textHeight = fmin(height, fmax(region.label.font.pointSize + 6., ceil(region.label.cell.cellSize.height)));
                    region.label.frame = NSMakeRect(textX, (height-textHeight)/2.,
                        fmax(0., width-textX-CGSGlassButtonRightPadding()), textHeight);
                }
                if (syncButton && [config[@"starLink"] boolValue]) {
                    CGSStyleStarLink(region, glass, hovered, pressed, enabled || runningButton,
                                     [config[@"starLinkStill"] boolValue]);
                    if (runningButton || region.runCube) CGSRunLoader(region, runningButton);
                }
                if ([role isEqualToString:@"config_glow"]) {
                    // Keep the entire light within a padded native region, rather
                    // than casting a shadow outside the clipped button bounds.
                    CGFloat t = [config[@"glowProgress"] doubleValue];
                    NSRect face = NSMakeRect(24., 34., fmax(1.,width-48.), fmax(1.,height-56.));
                    if (region.isFlipped) face.origin.y = 22.;
                    NSColor *glow = [NSColor colorWithSRGBRed:217./255 green:176./255 blue:1 alpha:1];
                    NSColor *base = [NSColor colorWithSRGBRed:100./255 green:61./255 blue:136./255 alpha:1];
                    glass.frame = face; glass.cornerRadius = 12.;
                    glass.tintColor = [[base blendedColorWithFraction:t ofColor:glow] colorWithAlphaComponent:.8];
                    region.layer.shadowOpacity = 0.;
                    CALayer *rim = nil;
                    for (CALayer *layer in region.layer.sublayers)
                        if ([layer.name isEqualToString:@"configGlowRim"]) rim = layer;
                    if (!rim) {
                        rim = [CALayer layer]; rim.name = @"configGlowRim";
                        [region.layer addSublayer:rim];
                        for (int i=1;i<=10;i++) {
                            CALayer *inner = [CALayer layer]; inner.name = @"inner";
                            [rim addSublayer:inner];
                        }
                        CALayer *reflection = [CALayer layer]; reflection.name = @"reflection";
                        [rim addSublayer:reflection];
                    }
                    [CATransaction begin]; [CATransaction setDisableActions:YES];
                    rim.frame = face; rim.cornerRadius = 12.; rim.borderWidth = 3.; rim.borderColor = glow.CGColor;
                    rim.shadowColor = glow.CGColor; rim.shadowOffset = CGSizeZero;
                    rim.shadowRadius = pressed ? 9. : 14.+5.*t; rim.shadowOpacity = enabled ? .95 : .15;
                    CGPathRef silhouette = CGPathCreateWithRoundedRect(rim.bounds,12.,12.,NULL);
                    rim.shadowPath = silhouette; CGPathRelease(silhouette);
                    int inset = 1;
                    for (CALayer *inner in rim.sublayers) {
                        if ([inner.name isEqualToString:@"inner"]) {
                            inner.frame = CGRectInset(rim.bounds,inset,inset);
                            inner.cornerRadius = fmax(2.,12.-inset); inner.borderWidth = 2.;
                            inner.borderColor = [glow colorWithAlphaComponent:.18*(1.-inset/11.)*(1.-t)].CGColor;
                            inset++;
                        } else {
                            inner.frame = CGRectMake(12., region.isFlipped ? face.size.height+12. : -18., fmax(1.,face.size.width-24.),4.);
                            inner.cornerRadius = 2.; inner.backgroundColor = [glow colorWithAlphaComponent:.12].CGColor;
                            inner.shadowColor = glow.CGColor; inner.shadowOpacity = enabled ? .65 : .1;
                            inner.shadowRadius = 12.; inner.shadowOffset = CGSizeZero;
                        }
                    }
                    region.label.frame = NSMakeRect(face.origin.x+8.,NSMidY(face)-9.,face.size.width-16.,18.);
                    region.label.textColor = [glow blendedColorWithFraction:t ofColor:base];
                    region.label.font = [NSFont boldSystemFontOfSize:13.];
                    region.symbol.hidden = YES;
                    [CATransaction commit];
                }
                if (viewerButton) {
                    glass.cornerRadius = fmin(10., fmin(width, height) / 2.);
                    region.label.hidden = !text.length;
                    region.layer.shadowOpacity = pressed ? .08 : hovered || active ? .22 : .12;
                }
                if (syncSplitter) {
                    // The divider is a real thin glass capsule. Qt owns the
                    // resize gesture; this decoration never intercepts it.
                    glass.style = NSGlassEffectViewStyleClear;
                    glass.cornerRadius = fmin(width, height) / 2.;
                    glass.tintColor = [accent colorWithAlphaComponent:pressed ? .14 : hovered ? .08 : .015];
                    region.label.hidden = YES;
                    region.symbol.hidden = YES;
                    region.layer.shadowColor = NSColor.blackColor.CGColor;
                    region.layer.shadowRadius = hovered || pressed ? 6. : 3.;
                    region.layer.shadowOffset = CGSizeMake(0., 0.);
                    region.layer.shadowOpacity = hovered || pressed ? .18 : .08;
                }
                if (syncInput) {
                    // Qt remains the real editor. Mirror its selection and
                    // cursor above the frosted plane so editing a frame
                    // number is as visible as the native control itself.
                    if (region.inputSelection == nil) {
                        region.inputSelection = [CALayer layer];
                        region.inputCaret = [CALayer layer];
                        [region.label setWantsLayer:YES];
                        [region.layer insertSublayer:region.inputSelection below:region.label.layer];
                        [region.layer addSublayer:region.inputCaret];
                        region.inputSelection.cornerRadius = 2.;
                    }
                    NSDictionary *attributes = @{NSFontAttributeName:region.label.font};
                    CGFloat textWidth = [text sizeWithAttributes:attributes].width;
                    CGFloat textLeft = NSMidX(region.label.frame) - textWidth / 2.;
                    NSUInteger start = (NSUInteger)fmax(0., fmin(text.length, [config[@"selectionStart"] doubleValue]));
                    NSUInteger length = (NSUInteger)fmax(0., fmin(text.length-start, [config[@"selectionLength"] doubleValue]));
                    NSUInteger caret = (NSUInteger)fmax(0., fmin(text.length, [config[@"caretPosition"] doubleValue]));
                    CGFloat selectionLeft = [[text substringToIndex:start] sizeWithAttributes:attributes].width;
                    CGFloat selectionWidth = [[text substringWithRange:NSMakeRange(start, length)] sizeWithAttributes:attributes].width;
                    CGFloat caretLeft = [[text substringToIndex:caret] sizeWithAttributes:attributes].width;
                    BOOL focused = [config[@"inputFocused"] boolValue] && enabled;
                    [CATransaction begin]; [CATransaction setDisableActions:YES];
                    region.inputSelection.frame = CGRectMake(textLeft+selectionLeft,
                        NSMinY(region.label.frame), selectionWidth, NSHeight(region.label.frame));
                    region.inputSelection.backgroundColor = [accent colorWithAlphaComponent:.40].CGColor;
                    region.inputSelection.hidden = !focused || length == 0;
                    region.inputCaret.frame = CGRectMake(textLeft+caretLeft,
                        NSMinY(region.label.frame)+1., 1., NSHeight(region.label.frame)-2.);
                    region.inputCaret.backgroundColor = region.label.textColor.CGColor;
                    region.inputCaret.hidden = !focused || length > 0;
                    [CATransaction commit];
                    if (focused && length == 0) {
                        if (![region.inputCaret animationForKey:@"blink"]) {
                            CAKeyframeAnimation *blink = [CAKeyframeAnimation animationWithKeyPath:@"opacity"];
                            blink.values = @[@1., @0.]; blink.keyTimes = @[@0., @.5];
                            blink.duration = 1.; blink.repeatCount = HUGE_VALF;
                            blink.calculationMode = kCAAnimationDiscrete;
                            [region.inputCaret addAnimation:blink forKey:@"blink"];
                        }
                    } else {
                        [region.inputCaret removeAnimationForKey:@"blink"];
                    }
                }
                if (syncLabel) {
                    region.layer.shadowOpacity = 0.;
                    CGFloat fontSize = config[@"fontSize"] == nil ? 12. : [config[@"fontSize"] doubleValue];
                    region.label.font = [NSFont systemFontOfSize:fmax(9., fmin(18., fontSize))
                        weight:active ? NSFontWeightSemibold : NSFontWeightRegular];
                    NSString *alignment = config[@"alignment"] ?: @"left";
                    region.label.alignment = [alignment isEqualToString:@"right"] ? NSTextAlignmentRight
                        : [alignment isEqualToString:@"center"] ? NSTextAlignmentCenter : NSTextAlignmentLeft;
                    CGFloat textHeight = wrapText ? ceil([region.label.cell cellSizeForBounds:NSMakeRect(0., 0., width, CGFLOAT_MAX)].height)
                        : fmax(18., region.label.font.pointSize+6.);
                    textHeight = fmin(height, textHeight);
                    region.label.frame = NSMakeRect(image ? 29. : 0., (height-textHeight)/2.,
                        fmax(0., width-(image ? 29. : 0.)), textHeight);
                }
                if (sequenceButton) {
                    // Keep the real material clear and the transport symbols
                    // neutral. Hover adds only a restrained system tint.
                    glass.tintColor = [accent colorWithAlphaComponent:pressed ? .20 : hovered ? .10 : .025];
                    region.layer.shadowOpacity = hovered ? .20 : 0.;
                    region.layer.shadowRadius = 7.;
                    region.symbol.contentTintColor = region.label.textColor;
                    CGFloat size = fmin(17., height - 12.);
                    region.symbol.frame = NSMakeRect((width-size)/2., (height-size)/2., size, size);
                }
                if (annotation) {
                    // The cyan green light is an accent around live system
                    // glass, never a painted opaque blue plate or backdrop.
                    glass.cornerRadius = 12.;
                    glass.tintColor = [accent colorWithAlphaComponent:pressed ? .16 : hovered ? .08 : .018];
                    region.layer.shadowRadius = hovered ? 14. : 0.;
                    region.layer.shadowOpacity = hovered ? .52 : 0.;
                    region.label.font = [NSFont systemFontOfSize:12. weight:NSFontWeightSemibold];
                    NSColor *ink = dark ? accent : [NSColor colorWithSRGBRed:.02 green:.35 blue:.34 alpha:1.];
                    region.label.textColor = ink;
                    region.label.alignment = NSTextAlignmentLeft;
                    region.label.frame = NSMakeRect(12., (height-18.)/2., fmax(0., width-42.), 18.);
                    region.symbol.contentTintColor = ink;
                    region.symbol.frame = NSMakeRect(width-23., (height-11.)/2., 11., 11.);
                }
                if (tooltip) region.label.frame = NSInsetRect(region.bounds, 7., 5.);
                if (memoryDetails) region.label.frame = NSInsetRect(region.bounds, 16., 16.);
                if (timelineTrack) {
                    // Both rail and handle are public NSGlassEffectViews.
                    // Only the progress tint is a layer inside the material.
                    // Reuse it on every seek, with no implicit position trail.
                    [CATransaction begin];
                    [CATransaction setDisableActions:YES];
                    region.layer.shadowOpacity = 0.;
                    region.label.hidden = YES;
                    glass.contentView.frame = glass.bounds;
                    glass.contentView.layer.cornerRadius = height / 2.;
                    glass.contentView.layer.masksToBounds = YES;
                    if (!region.timelineFill) {
                        region.timelineFill = [CALayer layer];
                        [glass.contentView.layer addSublayer:region.timelineFill];
                    }
                    CGFloat fraction = fmax(0., fmin(1., [config[@"fraction"] doubleValue]));
                    region.timelineFill.frame = CGRectMake(0., 0., width * fraction, height);
                    region.timelineFill.cornerRadius = height / 2.;
                    region.timelineFill.backgroundColor = [accent colorWithAlphaComponent:.55].CGColor;
                    [CATransaction commit];
                }
                if ([role isEqualToString:@"loader"]) {
                    region.alphaValue = 1.;
                    NSArray *frames;
                    @synchronized (NSProcessInfo.processInfo) { frames = CGSLoaderImages; }
                    if (!frames.count) return 0;
                    [CATransaction begin]; [CATransaction setDisableActions:YES];
                    if (!region.loaderOrb) {
                        region.loaderOrb = [CALayer layer];
                        region.loaderTrack = [CALayer layer];
                        region.loaderFill = [CALayer layer];
                        [region.layer addSublayer:region.loaderOrb];
                        [region.layer addSublayer:region.loaderTrack];
                        [region.loaderTrack addSublayer:region.loaderFill];
                        region.loaderOrb.contentsGravity = kCAGravityResizeAspect;
                        region.loaderOrb.contents = frames.firstObject;
                        CAKeyframeAnimation *animation = [CAKeyframeAnimation animationWithKeyPath:@"contents"];
                        animation.values = frames; animation.duration = 6.;
                        animation.calculationMode = kCAAnimationDiscrete;
                        animation.repeatCount = HUGE_VALF;
                        [region.loaderOrb addAnimation:animation forKey:@"orb"];
                    }
                    CGFloat orb = fmin([config[@"orbSize"] doubleValue], height-36.);
                    region.loaderOrb.frame = CGRectMake((width-orb)/2., 0., orb, orb);
                    region.loaderTrack.frame = CGRectMake(12.,height-15.,fmax(1.,width-24.),5.);
                    region.loaderTrack.backgroundColor = [NSColor colorWithWhite:dark ? 1. : 0. alpha:.14].CGColor;
                    region.loaderTrack.cornerRadius = 2.5;
                    region.loaderTrack.masksToBounds = YES;
                    double fraction = [config[@"fraction"] doubleValue];
                    CGFloat trackWidth = region.loaderTrack.bounds.size.width;
                    region.loaderFill.backgroundColor = [NSColor colorWithSRGBRed:1. green:.28 blue:.43 alpha:1.].CGColor;
                    region.loaderFill.cornerRadius = 2.5;
                    region.loaderFill.frame = CGRectMake(0.,0.,trackWidth*(fraction < 0 ? .24 : fmax(0.,fmin(1.,fraction))),5.);
                    if (fraction < 0) {
                        CABasicAnimation *oldBusy = (id)[region.loaderFill animationForKey:@"busy"];
                        if (!oldBusy || fabs([oldBusy.toValue doubleValue]-trackWidth*.76) > .1) {
                            CABasicAnimation *busy = [CABasicAnimation animationWithKeyPath:@"transform.translation.x"];
                            busy.fromValue = @0; busy.toValue = @(trackWidth*.76);
                            busy.duration = 1.; busy.autoreverses = YES; busy.repeatCount = HUGE_VALF;
                            busy.timingFunction = [CAMediaTimingFunction functionWithName:kCAMediaTimingFunctionEaseInEaseOut];
                            [region.loaderFill addAnimation:busy forKey:@"busy"];
                        }
                    } else [region.loaderFill removeAnimationForKey:@"busy"];
                    region.label.frame = NSMakeRect(5.,height-35.,width-10.,18.);
                    glass.cornerRadius = 18.;
                    [CATransaction commit];
                }
                if (syncButton && [config[@"userGuide"] boolValue])
                    CGSGuideButton(region,glass,[config[@"pointerInside"] boolValue],pressed);
                if (configGlow) [CATransaction commit];
                return 2;
            }
        } @catch (NSException *exception) {
            NSLog(@"Cell Universe native region update failed: %@", exception);
        }
        return 0;
    }
}

__attribute__((visibility("default")))
void CGSRemoveGlassRegion(void *pointer) {
    if (pointer == NULL || !NSThread.isMainThread) return;
    CGSNativeGlassRegion *region = (__bridge_transfer CGSNativeGlassRegion *)pointer;
    CGSNativeGlassPlane *plane = (CGSNativeGlassPlane *)region.superview;
    if (region.guideInk) CGSClearGuideMark(region);
    [region removeFromSuperview];
    if ([plane isKindOfClass:CGSNativeGlassPlane.class] && plane.subviews.count == 0) {
        NSView *root = plane.coordinateRoot;
        [plane removeFromSuperview];
        objc_setAssociatedObject(root, CGSGlassRegionPlaneKey, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
}
