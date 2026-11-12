#import <AppKit/AppKit.h>
#import <unistd.h>
@interface WindowDock : NSObject <NSApplicationDelegate>
@end
@implementation WindowDock
- (BOOL)applicationShouldHandleReopen:(NSApplication *)app hasVisibleWindows:(BOOL)visible {
    puts("activate"); fflush(stdout); return NO;
}
- (void)applicationDidBecomeActive:(NSNotification *)notification {
    puts("activate"); fflush(stdout);
}
@end
int main(int argc, const char **argv) {
 @autoreleasepool {
    if (argc != 3) return 2;
    NSApplication *app = [NSApplication sharedApplication];
    [[NSProcessInfo processInfo] setProcessName:[NSString stringWithUTF8String:argv[1]]];
    WindowDock *delegate = [WindowDock new]; app.delegate = delegate;
    [app setActivationPolicy:NSApplicationActivationPolicyRegular];
    NSImage *icon = [NSImage imageWithSystemSymbolName:[NSString stringWithUTF8String:argv[2]] accessibilityDescription:nil];
    app.applicationIconImage = [icon imageWithSymbolConfiguration:[NSImageSymbolConfiguration configurationWithPointSize:80 weight:NSFontWeightMedium]];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        char c; while (read(STDIN_FILENO, &c, 1) > 0) {}
        dispatch_async(dispatch_get_main_queue(), ^{ [app terminate:nil]; });
    });
    [app run];
 }
 return 0;
}
