#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#include <dlfcn.h>
#include <stdio.h>

static void check(BOOL ok, const char *message) {
    if (!ok) { fprintf(stderr, "FAIL %s\n", message); exit(1); }
    printf("PASS %s\n", message);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        check(argc == 2, "bridge path provided");
        void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        check(library != NULL, "bridge loads");
        void *(*create)(void *) = dlsym(library, "CGSCreateGlassRegion");
        int (*update)(void *, double, double, double, double, const char *) = dlsym(library, "CGSUpdateGlassRegion");
        void (*remove)(void *) = dlsym(library, "CGSRemoveGlassRegion");
        check(create && update && remove, "region ABI exports present");
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 640, 420)
            styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
        NSView *root = window.contentView;
        NSView *canvas = [[NSView alloc] initWithFrame:root.bounds];
        canvas.wantsLayer = YES;
        canvas.layer.backgroundColor = [NSColor colorWithSRGBRed:.05 green:.2 blue:.4 alpha:1].CGColor;
        [root addSubview:canvas];
        // A live animated backing layer stands in for the rendered canvas.
        // The material must sample it in the window without capturing it.
        CALayer *cell = [CALayer layer];
        cell.frame = CGRectMake(30, 30, 100, 100);
        cell.cornerRadius = 50.;
        cell.backgroundColor = NSColor.systemMintColor.CGColor;
        [canvas.layer addSublayer:cell];
        CABasicAnimation *motion = [CABasicAnimation animationWithKeyPath:@"position.x"];
        motion.fromValue = @80; motion.toValue = @500; motion.duration = 1.;
        motion.repeatCount = HUGE_VALF;
        [cell addAnimation:motion forKey:@"motion"];

        // Deliberately create the background last, as Qt can do after resize.
        void *buttonPointer = create((__bridge void *)root);
        void *labelPointer = create((__bridge void *)root);
        void *toolbarPointer = create((__bridge void *)root);
        NSView *button = (__bridge NSView *)buttonPointer;
        NSView *label = (__bridge NSView *)labelPointer;
        NSView *toolbar = (__bridge NSView *)toolbarPointer;
        check(buttonPointer && labelPointer && toolbarPointer, "review regions created");
        check(update(buttonPointer, 30, 30, 96, 36,
            "{\"visible\":true,\"dark\":true,\"role\":\"sync_button\",\"text\":\"Link\",\"symbol\":\"link\",\"red\":0.2,\"green\":0.8,\"blue\":0.6}") == 2,
            "review button uses native region");
        check(update(labelPointer, 140, 30, 150, 36,
            "{\"visible\":true,\"dark\":true,\"role\":\"sync_label\",\"text\":\"Frame 61\",\"fontSize\":12,\"alignment\":\"left\"}") == 2,
            "review header uses sharp native label");
        check(update(toolbarPointer, 16, 18, 608, 62,
            "{\"visible\":true,\"dark\":true,\"role\":\"sync_toolbar\"}") == 2,
            "review toolbar material installed");
        NSVisualEffectView *frosted = (id)toolbar.subviews.firstObject;
        NSGlassEffectView *glass = (id)button.subviews.firstObject;
        check([frosted isKindOfClass:NSVisualEffectView.class] &&
            frosted.blendingMode == NSVisualEffectBlendingModeWithinWindow &&
            frosted.material == NSVisualEffectMaterialHUDWindow &&
            frosted.state == NSVisualEffectStateActive,
            "frosted background samples this window with active public material");
        check([glass isKindOfClass:NSGlassEffectView.class] && glass.style == NSGlassEffectViewStyleClear &&
            !glass.hidden && fabs(glass.cornerRadius - 12.) < .01,
            "button has distinct clear Liquid Glass material");
        check(toolbar.superview.subviews.firstObject == toolbar,
            "late background stays below all buttons and labels");
        check(label.subviews.firstObject.hidden &&
            [[(NSTextField *)label.subviews[2] stringValue] isEqualToString:@"Frame 61"] &&
            [(NSTextField *)label.subviews[2] alignment] == NSTextAlignmentLeft,
            "header label has no glass backdrop and retains native text alignment");
        check([toolbar hitTest:NSMakePoint(20, 20)] == nil &&
            [frosted hitTest:NSMakePoint(20, 20)] == nil &&
            [button hitTest:NSMakePoint(20, 20)] == nil &&
            !toolbar.acceptsFirstResponder && !button.acceptsFirstResponder,
            "toolbar and button decoration cannot steal Qt clicks or keyboard focus");
        check(canvas.superview == root && canvas.subviews.count == 0 &&
            [cell animationForKey:@"motion"] != nil,
            "animated canvas hierarchy and motion remain untouched");
        NSView *plane = toolbar.superview;
        NSUInteger count = plane.subviews.count;
        update(toolbarPointer, 10, 10, 620, 78,
            "{\"visible\":true,\"dark\":false,\"role\":\"sync_toolbar\"}");
        check(plane.subviews.count == count && toolbar.subviews.firstObject == frosted &&
            NSEqualSizes(frosted.frame.size, NSMakeSize(620, 78)),
            "resize reuses native material without snapshots or additional surfaces");
        update(toolbarPointer, 10, 10, 620, 78, "{\"visible\":false}");
        check(toolbar.hidden, "hidden toolbar removes its material from display");
        check(update(buttonPointer, 30, 30, 76, 36,
            "{\"visible\":true,\"dark\":true,\"role\":\"sync_input\",\"text\":\"61\",\"inputFocused\":true,\"selectionStart\":0,\"selectionLength\":2,\"caretPosition\":2,\"red\":0.2,\"green\":0.8,\"blue\":0.6}") == 2,
            "frame input mirrors Qt text editing above the material");
        CALayer *selection = [button valueForKey:@"inputSelection"];
        CALayer *caret = [button valueForKey:@"inputCaret"];
        check(!selection.hidden && selection.frame.size.width > 8. && caret.hidden,
            "selected frame digits have a visible native selection");
        update(buttonPointer, 30, 30, 76, 36,
            "{\"visible\":true,\"dark\":true,\"role\":\"sync_input\",\"text\":\"61\",\"inputFocused\":true,\"selectionStart\":0,\"selectionLength\":0,\"caretPosition\":1}");
        NSTextField *inputLabel = (id)button.subviews[2];
        NSDictionary *inputAttributes = @{NSFontAttributeName:inputLabel.font};
        CGFloat expectedCaret = NSMidX(inputLabel.frame) - [@"61" sizeWithAttributes:inputAttributes].width / 2.
            + [@"6" sizeWithAttributes:inputAttributes].width;
        check(selection.hidden && !caret.hidden && [caret animationForKey:@"blink"] != nil &&
            fabs(caret.frame.origin.x-expectedCaret) < .01,
            "unselected frame input has a native blinking caret at Qt cursor position");
        update(buttonPointer, 30, 30, 76, 36,
            "{\"visible\":true,\"dark\":true,\"role\":\"sync_input\",\"text\":\"61\",\"inputFocused\":false}");
        check(selection.hidden && caret.hidden && caret.animationKeys.count == 0,
            "unfocused input hides selection and stops caret animation");
        remove(toolbarPointer); remove(labelPointer); remove(buttonPointer);
        check(root.subviews.count == 1 && root.subviews.firstObject == canvas,
            "review decoration cleanup preserves the canvas");
        [window orderOut:nil];
        printf("Native sync material structural checks passed. Pixel appearance and GPU rendering are not tested.\n");
    }
    return 0;
}
