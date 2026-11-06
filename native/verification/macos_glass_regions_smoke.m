#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#include <dlfcn.h>
#include <stdio.h>
static void check(BOOL ok, const char *message) {
    if (!ok) { fprintf(stderr,"FAIL %s\n",message); exit(1); }
    printf("PASS %s\n",message);
}
int main(int argc, const char **argv) {
    @autoreleasepool {
        check(argc == 2,"bridge path provided");
        void *library=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
        check(library != NULL,"bridge loads");
        void *(*create)(void *)=dlsym(library,"CGSCreateGlassRegion");
        int (*update)(void *,double,double,double,double,const char *)=dlsym(library,"CGSUpdateGlassRegion");
        void (*remove)(void *)=dlsym(library,"CGSRemoveGlassRegion");
        check(create && update && remove,"region ABI exports present");
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        NSWindow *window=[[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,640,420)
            styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
        NSView *root=window.contentView;
        // This represents the existing Qt/GL child: the bridge must not
        // reparent it or insert any sibling into its own content hierarchy.
        NSView *canvas=[[NSView alloc] initWithFrame:root.bounds];
        [root addSubview:canvas];
        void *pointer=create((__bridge void *)root);
        check(pointer != NULL,"native region created");
        NSView *region=(__bridge NSView *)pointer;
        NSView *plane = region.superview;
        check(plane.superview == root && root.subviews.lastObject == plane,"shared region plane sits above existing canvas");
        check(canvas.superview == root && canvas.subviews.count == 0,"canvas hierarchy remains untouched");
        const char *nav="{\"visible\":true,\"dark\":true,\"role\":\"navigation\",\"text\":\"Gallery\",\"symbol\":\"photo.on.rectangle\",\"red\":0.2,\"green\":0.8,\"blue\":0.6,\"active\":true,\"hovered\":true,\"enabled\":true,\"clip\":[0,0,140,28]}";
        check(update(pointer,20,30,140,28,nav)==2,"region reports actual macOS 26 glass");
        NSGlassEffectView *glass=(NSGlassEffectView *)region.subviews[0];
        check([glass isKindOfClass:NSGlassEffectView.class] && glass.style==NSGlassEffectViewStyleClear,"public clear system material");
        check([region hitTest:NSMakePoint(40,40)]==nil && !region.acceptsFirstResponder,"decoration passes all input through");
        NSTextField *label=(NSTextField *)region.subviews[2];
        NSImageView *icon=(NSImageView *)region.subviews[1];
        check([label.stringValue isEqualToString:@"Gallery"] && icon.image != nil,"native text and SF Symbol rendered in region");
        check(NSMaxX(icon.frame)<NSMinX(label.frame),"native icon and text have independent nonoverlapping layout");
        check(region.layer.shadowOpacity > .4,"hover uses native accent glow");
        NSView *lateCanvas = [[NSView alloc] initWithFrame:NSMakeRect(0,0,100,100)];
        [root addSubview:lateCanvas positioned:NSWindowAbove relativeTo:nil];
        [[NSNotificationCenter defaultCenter] postNotificationName:NSWindowDidUpdateNotification object:window];
        check(root.subviews.lastObject == plane,"one native plane returns above later Qt surfaces");
        [lateCanvas removeFromSuperview];
        const char *disabled="{\"visible\":true,\"dark\":true,\"role\":\"timeline\",\"text\":\"54\",\"red\":0.2,\"green\":0.8,\"blue\":0.6,\"enabled\":false,\"clip\":[5,0,70,28]}";
        check(update(pointer,70,50,80,28,disabled)==2 && fabs(region.alphaValue-.45)<.001,"disabled state keeps native material distinct");
        check(region.layer.mask != nil && [label.stringValue isEqualToString:@"54"],"slider clipping and native frame number applied");
        check(update(pointer,70,50,80,28,"{\"visible\":false}")==2 && region.hidden,"hidden control immediately hides region");
        void *trackPointer = create((__bridge void *)root);
        void *handlePointer = create((__bridge void *)root);
        NSView *trackRegion = (__bridge NSView *)trackPointer;
        NSView *handleRegion = (__bridge NSView *)handlePointer;
        const char *rail = "{\"visible\":true,\"dark\":true,\"role\":\"timeline_track\",\"fraction\":0.25,\"red\":0.2,\"green\":0.8,\"blue\":0.6}";
        const char *handle = "{\"visible\":true,\"dark\":true,\"role\":\"timeline_handle\",\"fontSize\":13,\"text\":\"75\",\"active\":true}";
        check(update(trackPointer,20,100,400,4,rail)==2 &&
              update(handlePointer,110,88,54,28,handle)==2,"timeline rail and numbered handle use actual system glass");
        NSGlassEffectView *trackGlass = (id)trackRegion.subviews[0];
        NSGlassEffectView *handleGlass = (id)handleRegion.subviews[0];
        check([trackGlass isKindOfClass:NSGlassEffectView.class] &&
              [handleGlass isKindOfClass:NSGlassEffectView.class] &&
              trackGlass.style == NSGlassEffectViewStyleClear &&
              handleGlass.style == NSGlassEffectViewStyleClear,"both timeline materials are public clear NSGlassEffectViews");
        CALayer *fill = trackGlass.contentView.layer.sublayers.lastObject;
        check(fill != nil && fabs(fill.frame.size.width - 100.) < .01,"native rail tint follows timeline fraction");
        NSUInteger regionCount = plane.subviews.count;
        check(update(handlePointer,230,88,54,28,handle)==2 && plane.subviews.count==regionCount,
              "moving timeline reuses the one handle region");
        check([[(NSTextField *)handleRegion.subviews[2] stringValue] isEqualToString:@"75"] &&
              [handleRegion hitTest:NSMakePoint(10,10)]==nil,"native number remains sharp and pointer input passes through");
        const char *end = "{\"visible\":true,\"role\":\"timeline_track\",\"fraction\":0.75}";
        update(trackPointer,20,100,400,4,end);
        check(trackGlass.contentView.layer.sublayers.lastObject==fill && fabs(fill.frame.size.width-300.)<.01 &&
              fill.animationKeys.count==0,"rail updates reuse one layer without stale animation");
        const char *transport = "{\"visible\":true,\"dark\":true,\"role\":\"sequence_button\",\"symbol\":\"play.fill\",\"red\":0.2,\"green\":0.8,\"blue\":0.6}";
        check(update(pointer,20,160,34,34,transport)==2 && icon.image != nil && glass.style==NSGlassEffectViewStyleClear,
              "compact playback uses live clear system glass and an SF Symbol");
        check(fabs(icon.frame.size.width-17.)<.01 && region.layer.shadowOpacity==0.,
              "small transport glyph remains clear without permanent glow");
        const char *annotation = "{\"visible\":true,\"dark\":true,\"role\":\"annotation_available\",\"text\":\"Previous Annotation Available\",\"symbol\":\"chevron.up\",\"red\":0.22,\"green\":0.89,\"blue\":0.82}";
        check(update(pointer,280,160,300,34,annotation)==2 && fabs(glass.cornerRadius-12.)<.01,
              "annotation has a rounded native clear glass plate");
        check(NSMaxX(label.frame)<NSMinX(icon.frame) && region.layer.shadowOpacity==0. && glass.tintColor.alphaComponent<.03,
              "annotation has a trailing upward chevron and transparent resting material");
        const char *annotationHover = "{\"visible\":true,\"dark\":true,\"role\":\"annotation_available\",\"text\":\"Previous Annotation Available\",\"symbol\":\"chevron.up\",\"hovered\":true,\"red\":0.22,\"green\":0.89,\"blue\":0.82}";
        check(update(pointer,280,160,300,34,annotationHover)==2 && region.layer.shadowOpacity>.5 && glass.tintColor.alphaComponent<.1,
              "annotation hover adds cyan green glow while keeping clear glass");
        check([region hitTest:NSMakePoint(10,10)]==nil,"annotation and transport decorations preserve Qt input");
        remove(trackPointer);
        remove(handlePointer);
        remove(pointer);
        check(root.subviews.count==1 && root.subviews[0]==canvas,"removal releases decoration and preserves canvas");
        [window orderOut:nil];
        printf("Native region structural acceptance passed. GPU appearance not tested.\n");
    }
    return 0;
}
