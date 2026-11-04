#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>
#include <dlfcn.h>
#include <stdio.h>
static void check(BOOL ok, const char *text) { if (!ok) {fprintf(stderr,"FAIL %s\n",text);exit(1);} printf("PASS %s\n",text); }
int main(int argc,const char **argv) { @autoreleasepool {
    check(argc==3,"bridge and packed original frames provided");
    void *lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); check(lib!=NULL,"bridge loaded");
    int (*prepare)(const void *,size_t)=dlsym(lib,"CGSPrepareLoaderFrames");
    void *(*create)(void *)=dlsym(lib,"CGSCreateGlassRegion");
    int (*update)(void *,double,double,double,double,const char *)=dlsym(lib,"CGSUpdateGlassRegion");
    void (*remove)(void *)=dlsym(lib,"CGSRemoveGlassRegion");
    NSData *data=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[2]]];
    check(prepare(data.bytes,data.length)==360,"all original orb frames decoded");
    [NSApplication sharedApplication]; [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    NSWindow *window=[[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,640,420)
        styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
    void *p=create((__bridge void *)window.contentView);check(p!=NULL,"loader region created");
    check(update(p,100,100,240,108,"{\"visible\":true,\"dark\":true,\"role\":\"loader\",\"orbSize\":72,\"fraction\":-1,\"enabled\":false}")==2,"actual NSGlassEffectView installed");
    NSView *region=(__bridge NSView *)p;
    CALayer *orb=[region valueForKey:@"loaderOrb"];
    CALayer *fill=[region valueForKey:@"loaderFill"];
    CAKeyframeAnimation *animation=(id)[orb animationForKey:@"orb"];
    check(animation.values.count==360 && animation.duration==6.,"original 60 fps cycle runs on Core Animation");
    check([fill animationForKey:@"busy"]!=nil,"indeterminate progress runs on Core Animation");
    check(region.alphaValue==1. && [region hitTest:NSMakePoint(20,20)]==nil,"disabled scientific pane keeps loading readable and input transparent");
    check(update(p,100,100,240,108,"{\"visible\":true,\"role\":\"loader\",\"orbSize\":72,\"fraction\":0.5}")==2,"real progress accepted");
    check([fill animationForKey:@"busy"]==nil && fabs(fill.bounds.size.width-108.)<.1,"real progress stops busy motion and uses exact fraction");
    update(p,0,0,0,0,"{\"visible\":false}");check(region.hidden,"hidden loader removed from display");
    remove(p);[window orderOut:nil];
    puts("Structural native loader checks passed; display frame pacing not measured.");
} return 0; }
