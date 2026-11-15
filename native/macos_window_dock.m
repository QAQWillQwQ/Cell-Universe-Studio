#import <AppKit/AppKit.h>
#import <unistd.h>
// Only this proxy's executable URL is eligible; never touch the Studio tile.
static NSArray *WithoutProxy(NSArray *tiles, NSString *path) {
    NSMutableArray *kept = [NSMutableArray array];
    for (id tile in tiles) {
        NSString *url = [tile isKindOfClass:[NSDictionary class]] ? tile[@"tile-data"][@"file-data"][@"_CFURLString"] : nil;
        NSURL *entry = [url isKindOfClass:[NSString class]] ? [NSURL URLWithString:url] : nil;
        if (!entry.isFileURL || ![entry.path.stringByStandardizingPath isEqualToString:path.stringByStandardizingPath])
            [kept addObject:tile];
    }
    return kept;
}
static void RemoveProxyPins(void) {
    NSString *path = NSProcessInfo.processInfo.arguments[0];
    BOOL changed = NO;
    for (NSString *key in @[@"persistent-apps", @"recent-apps"]) {
        id value = CFBridgingRelease(CFPreferencesCopyAppValue((__bridge CFStringRef)key, CFSTR("com.apple.dock")));
        if (![value isKindOfClass:[NSArray class]]) continue;
        NSArray *kept = WithoutProxy(value, path);
        if (kept.count == [value count]) continue;
        CFPreferencesSetAppValue((__bridge CFStringRef)key, (__bridge CFArrayRef)kept, CFSTR("com.apple.dock"));
        BOOL saved = CFPreferencesAppSynchronize(CFSTR("com.apple.dock"));
        fprintf(stderr, "dock_proxy cleanup key=%s removed=%lu saved=%d\n", key.UTF8String,
                (unsigned long)([value count] - kept.count), saved);
        changed |= saved;
    }
    if (changed) {
        // Dock caches fixed tiles. Reload only when an actual stale proxy pin
        // was removed; ordinary window closes never restart Dock.
        NSTask *reload = [NSTask new]; reload.executableURL = [NSURL fileURLWithPath:@"/usr/bin/killall"];
        reload.arguments = @[@"Dock"]; NSError *error = nil;
        BOOL launched = [reload launchAndReturnError:&error];
        fprintf(stderr, "dock_proxy reload launched=%d error=%s\n", launched, error.description.UTF8String ?: "none");
    }
    fflush(stderr);
}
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
    if (argc == 2 && !strcmp(argv[1], "--self-check")) {
        NSString *path = @"/tmp/Studio.app/Contents/Frameworks/CellUniverseWindowDock";
        NSDictionary *proxy = @{@"tile-data": @{@"file-data": @{@"_CFURLString": [NSURL fileURLWithPath:path].absoluteString}}};
        NSDictionary *other = @{@"tile-data": @{@"file-data": @{@"_CFURLString": @"file:///Applications/Other.app/"}}};
        NSArray *result = WithoutProxy(@[proxy, other, proxy, @{}], path);
        return ([result isEqual:@[other, @{}]] && [WithoutProxy(@[other], path) isEqual:@[other]]) ? 0 : 3;
    }
    if (argc == 3 && !strcmp(argv[1], "--check-image")) {
        NSImage *image = [[NSImage alloc] initWithContentsOfFile:[NSString stringWithUTF8String:argv[2]]];
        return image.isValid && image.size.width > 0 && image.size.height > 0 ? 0 : 4;
    }
    if (argc != 3 && argc != 4) return 2;
    fprintf(stderr, "dock_proxy started pid=%d title=%s\n", getpid(), argv[1]); fflush(stderr);
    RemoveProxyPins();
    NSApplication *app = [NSApplication sharedApplication];
    [[NSProcessInfo processInfo] setProcessName:[NSString stringWithUTF8String:argv[1]]];
    WindowDock *delegate = [WindowDock new]; app.delegate = delegate;
    [app setActivationPolicy:NSApplicationActivationPolicyRegular];
    NSImage *icon = argc == 4 ? [[NSImage alloc] initWithContentsOfFile:[NSString stringWithUTF8String:argv[3]]] : nil;
    if (!icon.isValid) {
        if (argc == 4) { fprintf(stderr, "dock_proxy invalid_icon path=%s\n", argv[3]); fflush(stderr); }
        icon = [NSImage imageWithSystemSymbolName:[NSString stringWithUTF8String:argv[2]] accessibilityDescription:nil];
        icon = [icon imageWithSymbolConfiguration:[NSImageSymbolConfiguration configurationWithPointSize:80 weight:NSFontWeightMedium]];
    }
    app.applicationIconImage = icon;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        char c; while (read(STDIN_FILENO, &c, 1) > 0) {}
        dispatch_async(dispatch_get_main_queue(), ^{
            fprintf(stderr, "dock_proxy owner_pipe_closed pid=%d\n", getpid()); fflush(stderr);
            [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
            RemoveProxyPins();
            [app terminate:nil];
        });
    });
    [app run];
 }
 return 0;
}
