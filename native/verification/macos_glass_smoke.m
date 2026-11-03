#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#include <dlfcn.h>
#include <stdio.h>

static void require(BOOL value, const char *description) {
    if (!value) { fprintf(stderr, "FAIL %s\n", description); exit(1); }
    fprintf(stdout, "PASS %s\n", description);
}
int main(int argc, const char *argv[]) {
    @autoreleasepool {
        require(argc == 3, "library and glyph mask arguments");
        void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        require(library != NULL, "native library loads");
        int (*install)(void *, double, double, double, double, double, int, int, int) = dlsym(library, "CGSInstallGlass");
        int (*sync)(void *) = dlsym(library, "CGSSynchronizeGlass");
        void (*remove)(void *) = dlsym(library, "CGSRemoveGlass");
        int (*installGlyph)(void *, const char *, int) = dlsym(library, "CGSInstallGlyphGlass");
        require(install && sync && remove && installGlyph, "public bridge symbols");
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 640, 420) styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
        NSView *parent = window.contentView;
        NSView *host = [[NSView alloc] initWithFrame:NSMakeRect(20, 30, 220, 190)];
        [parent addSubview:host];
        [window orderFront:nil];
        void *pointer = (__bridge void *)host;
        require(install(pointer, 22, .1, .16, .25, .12, 1, 1, 1) == 2, "macOS 26 reports NSGlassEffectView");
        require(parent.subviews.count == 2, "one material sibling per host");
        NSVisualEffectView *effect = (NSVisualEffectView *)parent.subviews[0];
        require([effect isKindOfClass:NSVisualEffectView.class], "native vibrancy sampler attached");
        require([effect.subviews[0] isKindOfClass:NSGlassEffectView.class], "public system glass view attached");
        require([effect hitTest:NSMakePoint(40, 40)] == nil, "material never intercepts pointer input");
        require(!window.opaque, "desktop blending makes window transparent");
        host.frame = NSMakeRect(30, 40, 240, 210);
        require(NSEqualRects(host.frame, effect.frame), "frame notification follows host resize");
        host.hidden = YES;
        require(sync(pointer) && effect.hidden, "hidden host hides native sibling");
        host.hidden = NO;
        host.alphaValue = .65;
        require(sync(pointer) && !effect.hidden && fabs(effect.alphaValue - .65) < .001, "show and alpha stay synchronized");
        require(install(pointer, 22, .1, .16, .25, .12, 0, 1, 0) == 2 && parent.subviews.count == 2, "reinstall replaces material without stacking");
        effect = (NSVisualEffectView *)parent.subviews[0];
        NSView *newParent = [[NSView alloc] initWithFrame:NSMakeRect(280, 0, 300, 400)];
        [parent addSubview:newParent];
        [host removeFromSuperview];
        [newParent addSubview:host];
        require(sync(pointer) && effect.superview == newParent, "material follows reparented host");
        remove(pointer);
        require(newParent.subviews.count == 1 && !sync(pointer), "remove drops attachment and material");
        host.alphaValue = 1.0;
        require(installGlyph(pointer, argv[2], 1) == 2, "startup glyph installs public system glass");
        effect = (NSVisualEffectView *)newParent.subviews[0];
        require(fabs(effect.alphaValue - .32) < .001, "startup material keeps its original subtle alpha");
        host.alphaValue = .5;
        require(sync(pointer) && fabs(effect.alphaValue - .16) < .001, "host fading preserves glyph material alpha");
        remove(pointer);
        NSClipView *clip = [[NSClipView alloc] initWithFrame:NSMakeRect(20, 20, 100, 100)];
        NSView *document = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, 240, 200)];
        clip.documentView = document;
        [parent addSubview:clip];
        pointer = (__bridge void *)document;
        require(install(pointer, 22, .1, .16, .25, .12, 1, 1, 0) == 2, "scrolled surface installs system glass");
        effect = (NSVisualEffectView *)clip.subviews[0];
        require(effect.maskImage != nil && effect.subviews[0].layer.mask != nil, "scroll viewport clips blur and glass together");
        [clip scrollToPoint:NSMakePoint(40, 30)];
        require(sync(pointer) && effect.maskImage != nil, "scroll changes retain viewport mask");
        remove(pointer);
        [window orderOut:nil];
        fprintf(stdout, "Native glass acceptance passed.\n");
    }
    return 0;
}
