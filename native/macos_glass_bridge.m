#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#import <objc/runtime.h>

// Keep the Cocoa implementation behind a C ABI so the packaged Qt/Python
// application can use native macOS glass without depending on PyObjC.

static void *CGSGlassAttachmentKey = &CGSGlassAttachmentKey;

@interface CGSGlassAttachment : NSObject
@property(nonatomic, weak) NSView *host;
@property(nonatomic, strong) NSView *effect;
- (void)synchronizeFrame;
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

    // The effect is a sibling below the Qt native view. This keeps Qt text and
    // controls above the material while allowing the material to sample the
    // window behind the transparent Qt surface.
    if (effect.superview != parent) {
        [effect removeFromSuperview];
        [parent addSubview:effect positioned:NSWindowBelow relativeTo:host];
    }
    if (!NSEqualRects(effect.frame, host.frame)) {
        effect.frame = host.frame;
    }
    if (effect.hidden != host.hidden) {
        effect.hidden = host.hidden;
    }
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
    return 1;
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
                    double alpha) {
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
            CGFloat radius = (CGFloat)fmax(0.0, cornerRadius);
            NSView *effect = nil;
            int materialKind = 0;

            if (@available(macOS 26.0, *)) {
                NSGlassEffectView *glass =
                    [[NSGlassEffectView alloc] initWithFrame:host.frame];
                glass.style = NSGlassEffectViewStyleRegular;
                glass.cornerRadius = radius;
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
                effect = glass;
                materialKind = 2;
            } else {
                NSVisualEffectView *vibrancy =
                    [[NSVisualEffectView alloc] initWithFrame:host.frame];
                vibrancy.material = NSVisualEffectMaterialHUDWindow;
                vibrancy.blendingMode = NSVisualEffectBlendingModeBehindWindow;
                vibrancy.state = NSVisualEffectStateActive;
                vibrancy.wantsLayer = YES;
                vibrancy.layer.cornerRadius = radius;
                vibrancy.layer.masksToBounds = YES;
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
            host.postsFrameChangedNotifications = YES;
            [[NSNotificationCenter defaultCenter]
                addObserver:attachment
                   selector:@selector(hostFrameDidChange:)
                       name:NSViewFrameDidChangeNotification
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
void CGSSynchronizeGlass(void *nativeView) {
    if (nativeView == NULL || ![NSThread isMainThread]) {
        return;
    }
    @autoreleasepool {
        @try {
            NSView *host = (__bridge NSView *)nativeView;
            CGSGlassAttachment *attachment = objc_getAssociatedObject(
                host,
                CGSGlassAttachmentKey
            );
            [attachment synchronizeFrame];
        } @catch (NSException *exception) {
            NSLog(@"Cell Genesis native glass sync failed: %@", exception);
        }
    }
}
