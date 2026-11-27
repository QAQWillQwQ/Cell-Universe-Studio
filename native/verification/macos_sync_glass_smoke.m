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
        double (*buttonWidth)(const char *, const char *, double) = dlsym(library, "CGSMeasureGlassButtonWidth");
        check(create && update && remove && buttonWidth, "region and native text measurement ABI exports present");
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
        check(update(buttonPointer, 30, 30, 108, 40,
            "{\"visible\":true,\"dark\":true,\"role\":\"sync_button\",\"text\":\"Link\",\"symbol\":\"link\",\"fontSize\":14,\"red\":0.2,\"green\":0.8,\"blue\":0.6}") == 2,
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
        void *guidePointer = create((__bridge void *)root);
        NSView *guide = (__bridge NSView *)guidePointer;
        for (int state = 0; state < 3; state++) {
            NSDictionary *config = @{@"visible":@YES, @"role":@"sync_button", @"userGuide":@YES,
                @"text":@"Guide", @"pointerInside":@(state != 0), @"pressed":@(state == 2)};
            NSData *json = [NSJSONSerialization dataWithJSONObject:config options:0 error:nil];
            NSString *raw = [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding];
            check(update(guidePointer, 220, 30, 66, 38, raw.UTF8String) == 2,
                "guide uses its native material");
            NSGlassEffectView *guideGlass = (id)guide.subviews.firstObject;
            check(guide.layer.masksToBounds && guide.layer.cornerRadius == 19. &&
                guide.layer.shadowOpacity == 0. && guideGlass.contentView.layer.sublayers.count == 12,
                "guide clips its material and colors to one capsule at rest, on hover and on press");
        }
        remove(guidePointer);
        NSImageView *actionSymbol = (id)button.subviews[1];
        NSTextField *actionLabel = (id)button.subviews[2];
        NSColor *symbolInk = [actionSymbol.contentTintColor colorUsingColorSpace:NSColorSpace.sRGBColorSpace];
        check(actionSymbol.image.isTemplate && NSWidth(actionSymbol.frame) == 20. &&
            symbolInk.greenComponent > .8 && symbolInk.alphaComponent == 1.,
            "action symbol has larger template geometry and bright semantic tint");
        check(actionLabel.font.pointSize == 14. && NSHeight(actionLabel.frame) >= 20. &&
            NSContainsRect(button.bounds, actionSymbol.frame) && NSContainsRect(button.bounds, actionLabel.frame) &&
            NSMaxX(actionSymbol.frame) < NSMinX(actionLabel.frame),
            "requested button font fits without clipping or overlapping its symbol");
        NSArray<NSString *> *titles = @[@"Link", @"Clear", @"Undo", @"Earlier", @"Detach", @"Labels", @"Save", @"Editor",
            @"Display on lineage tree", @"Very long action label with complete text"];
        for (NSNumber *size in @[@13., @17.]) {
            double fontSize = size.doubleValue;
            double previous = 0.;
            for (NSString *title in titles) {
                double required = buttonWidth(title.UTF8String, "link", fontSize);
                NSDictionary *config = @{@"visible":@YES, @"dark":@YES, @"role":@"sync_button",
                    @"text":title, @"symbol":@"link", @"fontSize":size};
                NSData *json = [NSJSONSerialization dataWithJSONObject:config options:0 error:nil];
                NSString *raw = [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding];
                update(buttonPointer, 30, 30, required, 40, raw.UTF8String);
                CGFloat actualCellWidth = actionLabel.cell.cellSize.width;
                CGFloat glyphWidth = [title sizeWithAttributes:@{NSFontAttributeName:actionLabel.font}].width;
                NSRect textRect = [actionLabel.cell titleRectForBounds:actionLabel.bounds];
                if (required <= 0. || actionLabel.lineBreakMode != NSLineBreakByClipping ||
                    NSWidth(actionLabel.frame) < ceil(actualCellWidth) || NSWidth(textRect) < glyphWidth ||
                    ![actionLabel.stringValue isEqualToString:title]) {
                    fprintf(stderr, "text-fit %s font %.0f region %.2f cell %.2f text %.2f glyph %.2f\n",
                        title.UTF8String, fontSize, required, actualCellWidth, NSWidth(textRect), glyphWidth);
                    check(NO, "complete native button title fits at measured width");
                }
                previous = required;
            }
            check(previous > buttonWidth("Link", "link", fontSize) + 100.,
                "long native labels expand their button instead of truncating or using equal widths");
        }
        check(buttonWidth("", "arrow.up.left.and.arrow.down.right", 13.) == 36. &&
            buttonWidth(NULL, "link", 13.) == 0., "icon-only and invalid text measurement is bounded");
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
        void *viewerPointer = create((__bridge void *)root);
        NSView *viewer = (__bridge NSView *)viewerPointer;
        update(viewerPointer, 320, 100, 30, 30,
            "{\"visible\":true,\"dark\":true,\"role\":\"viewer_button\",\"symbol\":\"globe\",\"red\":0.2,\"green\":0.8,\"blue\":0.9,\"active\":true}");
        NSGlassEffectView *viewerGlass = (id)viewer.subviews.firstObject;
        NSImageView *viewerSymbol = (id)viewer.subviews[1];
        check([viewerGlass isKindOfClass:NSGlassEffectView.class] && !viewerGlass.hidden &&
            viewerGlass.style == NSGlassEffectViewStyleClear && viewerSymbol.image != nil &&
            viewerSymbol.image.isTemplate && NSWidth(viewerSymbol.frame) == 20. &&
            NSContainsRect(viewer.bounds, viewerSymbol.frame) &&
            [viewer hitTest:NSMakePoint(15, 15)] == nil,
            "shared viewer buttons use clear native glass and fitting pointer-transparent symbols");
        for (NSString *name in @[@"chevron.left", @"chevron.right", @"plus", @"globe", @"eye.slash",
                 @"magnifyingglass", @"number", @"arrow.triangle.branch", @"wrench.and.screwdriver",
                 @"arrow.up.left.and.arrow.down.right", @"arrow.down.right.and.arrow.up.left",
                 @"square.3.layers.3d", @"point.topleft.down.to.point.bottomright.curvepath",
                 @"rectangle", @"chevron.up", @"chevron.down"]) {
            if ([NSImage imageWithSystemSymbolName:name accessibilityDescription:nil] == nil) {
                fprintf(stderr, "missing viewer symbol %s\n", name.UTF8String);
                check(NO, "shared viewer symbol exists");
            }
        }
        check(YES, "all shared viewer control symbols exist in the native symbol catalog");
        void *markPointer = create((__bridge void *)root);
        NSView *mark = (__bridge NSView *)markPointer;
        const char *ringConfig = "{\"visible\":true,\"role\":\"guide_ring\",\"step\":\"pick\"}";
        check(update(markPointer, 180, 90, 56, 56, ringConfig) == 2, "guide creates SwiftUI ring");
        NSView *ink = mark.subviews.lastObject;
        check(mark.subviews.count == 4 && mark.subviews.firstObject.hidden &&
            [ink hitTest:NSMakePoint(28,28)] == nil && !ink.acceptsFirstResponder && !ink.opaque,
            "only the transparent pass through ink host is visible");
        check(update(markPointer, 170, 90, 88, 48, ringConfig) == 2 &&
            mark.subviews.lastObject == ink && NSEqualSizes(ink.frame.size, mark.bounds.size),
            "moving and resizing the target keeps the live drawing");
        const char *captionConfig = "{\"visible\":true,\"role\":\"guide_caption\",\"text\":\"O\","
            "\"contours\":[[[4,4],[28,4],[28,28],[4,28]],[[11,11],[21,11],[21,21],[11,21]]]}";
        check(update(markPointer, 100, 100, 36, 34, captionConfig) == 2 &&
            mark.subviews.count == 4 && mark.subviews.lastObject != ink && !ink.superview,
            "caption replaces the prior drawing using the supplied glyph contours");
        check(update(markPointer, 100, 100, 36, 34, "{\"visible\":false}") == 2 &&
            mark.hidden && mark.subviews.count == 3, "hiding the guide detaches its drawing timeline");
        check(update(markPointer, 180, 90, 56, 56, ringConfig) == 2 && !mark.hidden &&
            mark.subviews.count == 4 && mark.subviews.lastObject != ink, "reopening starts fresh ink");
        remove(markPointer);
        void *splitterPointer = create((__bridge void *)root);
        NSView *splitter = (__bridge NSView *)splitterPointer;
        update(splitterPointer, 308, 10, 8, 390,
            "{\"visible\":true,\"dark\":true,\"role\":\"sync_splitter\",\"hovered\":true,\"red\":0.5,\"green\":0.8,\"blue\":1.0}");
        NSGlassEffectView *splitterGlass = (id)splitter.subviews.firstObject;
        check([splitterGlass isKindOfClass:NSGlassEffectView.class] && !splitterGlass.hidden &&
            splitterGlass.style == NSGlassEffectViewStyleClear && fabs(splitterGlass.cornerRadius - 4.) < .01 &&
            splitter.subviews[1].hidden && splitter.subviews[2].hidden &&
            [splitter hitTest:NSMakePoint(4, 40)] == nil && !splitter.acceptsFirstResponder,
            "splitter uses a real narrow glass capsule without stealing resize gestures");
        for (BOOL reverse = NO; ; reverse = YES) {
            const char *toolbarConfig = "{\"visible\":true,\"dark\":true,\"role\":\"sync_toolbar\"}";
            const char *splitterConfig = "{\"visible\":true,\"dark\":true,\"role\":\"sync_splitter\"}";
            if (!reverse) update(toolbarPointer, 16, 18, 608, 62, toolbarConfig);
            update(splitterPointer, 308, 10, 8, 390, splitterConfig);
            if (reverse) update(toolbarPointer, 16, 18, 608, 62, toolbarConfig);
            NSArray *stack = toolbar.superview.subviews;
            NSUInteger splitterIndex = [stack indexOfObjectIdenticalTo:splitter];
            NSUInteger toolbarIndex = [stack indexOfObjectIdenticalTo:toolbar];
            check(splitterIndex < toolbarIndex && toolbarIndex < [stack indexOfObjectIdenticalTo:button] &&
                toolbarIndex < [stack indexOfObjectIdenticalTo:viewer],
                reverse ? "reversed painting keeps divider below backgrounds and controls"
                        : "late divider stays below floating backgrounds and controls");
            if (reverse) break;
        }
        update(splitterPointer, 10, 200, 620, 8,
            "{\"visible\":true,\"dark\":false,\"role\":\"sync_splitter\",\"pressed\":true}");
        check(fabs(splitterGlass.cornerRadius - 4.) < .01 &&
            NSEqualSizes(splitterGlass.bounds.size, NSMakeSize(620, 8)),
            "horizontal splitter reuses the same glass geometry");
        remove(viewerPointer); remove(splitterPointer);
        update(buttonPointer, 30, 30, 36, 36,
            "{\"visible\":true,\"dark\":false,\"role\":\"sync_button\",\"text\":\"\",\"symbol\":\"arrow.up.left.and.arrow.down.right\",\"red\":0.2,\"green\":0.8,\"blue\":0.6,\"clip\":[0,0,36,36]}");
        symbolInk = [actionSymbol.contentTintColor colorUsingColorSpace:NSColorSpace.sRGBColorSpace];
        check(NSContainsRect(button.bounds, actionSymbol.frame) &&
            NSEqualSizes(actionSymbol.frame.size, NSMakeSize(20, 20)) && button.layer.mask == nil &&
            symbolInk.greenComponent < .8,
            "compact expand symbol stays inside its unclipped control with light theme contrast");
        update(buttonPointer, 30, 30, 36, 36,
            "{\"visible\":true,\"dark\":true,\"enabled\":false,\"role\":\"sync_button\",\"symbol\":\"link\"}");
        check(button.alphaValue < .5 && actionSymbol.image != nil,
            "disabled actions stay distinguishable without losing their symbol");
        void *tooltipPointer = create((__bridge void *)root);
        NSView *tooltip = (__bridge NSView *)tooltipPointer;
        check(update(tooltipPointer, 200, 100, 210, 34,
            "{\"visible\":true,\"dark\":true,\"role\":\"tooltip\",\"text\":\"Expand pane (Esc)\"}") == 2 &&
            [tooltip.subviews.firstObject isKindOfClass:NSGlassEffectView.class] &&
            !tooltip.subviews.firstObject.hidden &&
            [[(NSTextField *)tooltip.subviews[2] stringValue] isEqualToString:@"Expand pane (Esc)"] &&
            NSContainsRect(tooltip.bounds, tooltip.subviews[2].frame) &&
            [tooltip hitTest:NSMakePoint(12, 12)] == nil,
            "tooltip uses native glass and readable text without intercepting the pointer");
        NSArray *tooltipCases = @[
            @[@"Synchronized views", @184., @50.],
            @[@"Single click: synchronized views. Double click: independent window.", @551., @50.],
            @[@"Single click: synchronized views. Double click: independent window.", @392., @44.]
        ];
        for (NSArray *test in tooltipCases) {
            NSString *title = test[0];
            double tooltipWidth = [test[1] doubleValue];
            double tooltipHeight = [test[2] doubleValue];
            NSDictionary *config = @{@"visible":@YES, @"dark":@YES, @"role":@"tooltip", @"text":title};
            NSData *json = [NSJSONSerialization dataWithJSONObject:config options:0 error:nil];
            NSString *raw = [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding];
            update(tooltipPointer, 200, 100, tooltipWidth, tooltipHeight, raw.UTF8String);
            NSTextField *tooltipLabel = (id)tooltip.subviews[2];
            NSSize needed = [tooltipLabel.cell cellSizeForBounds:
                NSMakeRect(0., 0., NSWidth(tooltipLabel.bounds), CGFLOAT_MAX)];
            NSRect textRect = [tooltipLabel.cell titleRectForBounds:tooltipLabel.bounds];
            NSRect glyphBounds = [tooltipLabel.attributedStringValue boundingRectWithSize:
                NSMakeSize(NSWidth(textRect), CGFLOAT_MAX)
                options:NSStringDrawingUsesLineFragmentOrigin | NSStringDrawingUsesFontLeading];
            printf("tooltip-fit %s region %.0fx%.0f label %.0fx%.0f cell %.2fx%.2f glyph height %.2f\n",
                title.UTF8String, tooltipWidth, tooltipHeight, NSWidth(tooltipLabel.bounds), NSHeight(tooltipLabel.bounds),
                needed.width, needed.height, NSHeight(glyphBounds));
            check(tooltipLabel.font.pointSize == 13. && !tooltipLabel.usesSingleLineMode &&
                tooltipLabel.lineBreakMode == NSLineBreakByWordWrapping &&
                needed.height <= NSHeight(tooltipLabel.bounds) && NSHeight(glyphBounds) <= NSHeight(textRect) &&
                [tooltipLabel.stringValue isEqualToString:title],
                "real Qt tooltip allocation fits complete native text without clipping");
        }
        remove(tooltipPointer);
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
