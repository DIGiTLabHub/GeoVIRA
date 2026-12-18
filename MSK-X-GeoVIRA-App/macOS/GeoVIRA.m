#import <Cocoa/Cocoa.h>

@interface Launcher : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property(strong) NSWindow *window;
@property(strong) NSTask *server;
@property(strong) NSTextField *status;
@property(strong) NSButton *workbench, *models;
@property(strong) NSProgressIndicator *spinner;
@property(copy) NSString *instance;
@property BOOL ready, quitting;
@end

@implementation Launcher
- (void)openPage:(NSString *)path {
    if (!self.ready || !self.server.running) return;
    NSURL *url=[NSURL URLWithString:[@"http://127.0.0.1:7860/" stringByAppendingString:path]];
    NSURL *browser=[NSURL fileURLWithPath:@"/Applications/ego lite.app"];
    if ([[NSFileManager defaultManager] fileExistsAtPath:browser.path]) {
        [[NSWorkspace sharedWorkspace] openURLs:@[url] withApplicationAtURL:browser
            configuration:[NSWorkspaceOpenConfiguration configuration] completionHandler:^(NSRunningApplication *app,NSError *error){
                if(error) dispatch_async(dispatch_get_main_queue(), ^{
                    self.status.stringValue=[@"Open this address in Ego Lite\n" stringByAppendingString:url.absoluteString];
                });
            }];
    } else {
        self.status.stringValue=[@"Open this address in your browser\n" stringByAppendingString:url.absoluteString];
    }
}
- (void)browse:(id)sender { [self openPage:@"workbench"]; }
- (void)manage:(id)sender { [self openPage:@"models"]; }
- (void)failed:(NSString *)reason {
    self.ready=NO;
    self.models.enabled=self.workbench.enabled=NO;
    [self.spinner stopAnimation:nil];
    self.status.stringValue=reason;
}
- (void)check {
    if(self.quitting || !self.server.running || self.ready) return;
    NSURL *url=[NSURL URLWithString:@"http://127.0.0.1:7860/api/status"];
    NSURLRequest *req=[NSURLRequest requestWithURL:url cachePolicy:NSURLRequestReloadIgnoringLocalCacheData timeoutInterval:2];
    [[[NSURLSession sharedSession] dataTaskWithRequest:req completionHandler:^(NSData *data,NSURLResponse *response,NSError *error){
        id result=data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
        dispatch_async(dispatch_get_main_queue(), ^{
            if(self.quitting || !self.server.running) return;
            if([result isKindOfClass:NSDictionary.class] && [self.instance isEqual:result[@"instance"]] && [result[@"ready"] boolValue]) {
                self.ready=YES;
                [self.spinner stopAnimation:nil];
                self.status.stringValue=@"Ready on 127.0.0.1:7860\nKeep GeoVIRA open while using the workbench.";
                self.models.enabled=self.workbench.enabled=YES;
                if(![NSProcessInfo.processInfo.arguments containsObject:@"--no-open"]) [self browse:nil];
            } else {
                [self performSelector:@selector(check) withObject:nil afterDelay:0.8];
            }
        });
    }] resume];
}
- (NSButton *)button:(NSString *)title action:(SEL)action x:(CGFloat)x width:(CGFloat)width {
    NSButton *b=[NSButton buttonWithTitle:title target:self action:action];
    b.frame=NSMakeRect(x,24,width,36);
    [self.window.contentView addSubview:b];
    return b;
}
- (void)quit:(id)sender { [NSApp terminate:nil]; }
- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    NSMenu *menu=[NSMenu new], *appMenu=[NSMenu new];
    NSMenuItem *item=[menu addItemWithTitle:@"GeoVIRA" action:nil keyEquivalent:@""];
    [appMenu addItemWithTitle:@"Quit GeoVIRA" action:@selector(terminate:) keyEquivalent:@"q"];
    item.submenu=appMenu;
    NSApp.mainMenu=menu;
    self.window=[[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,480,215)
        styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable|NSWindowStyleMaskMiniaturizable
        backing:NSBackingStoreBuffered defer:NO];
    self.window.releasedWhenClosed=NO;
    self.window.title=@"GeoVIRA";
    self.window.delegate=self;
    NSView *view=self.window.contentView;
    NSImageView *icon=[NSImageView imageViewWithImage:NSApp.applicationIconImage];
    icon.frame=NSMakeRect(20,115,80,80);
    [view addSubview:icon];
    NSTextField *title=[NSTextField labelWithString:@"GeoVIRA"];
    title.font=[NSFont systemFontOfSize:25 weight:NSFontWeightSemibold];
    title.frame=NSMakeRect(112,156,320,32);
    [view addSubview:title];
    NSTextField *sub=[NSTextField labelWithString:@"Local X-ray workbench  ·  Research use only"];
    sub.textColor=NSColor.secondaryLabelColor;
    sub.frame=NSMakeRect(112,132,350,20);
    [view addSubview:sub];
    self.spinner=[[NSProgressIndicator alloc] initWithFrame:NSMakeRect(428,151,20,20)];
    self.spinner.style=NSProgressIndicatorStyleSpinning;
    self.spinner.displayedWhenStopped=NO;
    [view addSubview:self.spinner];
    [self.spinner startAnimation:nil];
    self.status=[NSTextField wrappingLabelWithString:@"Starting the local server and loading measurement models…"];
    self.status.frame=NSMakeRect(30,68,422,45);
    [view addSubview:self.status];
    [self button:@"Quit" action:@selector(quit:) x:22 width:78];
    self.models=[self button:@"Manage Models" action:@selector(manage:) x:145 width:145];
    self.workbench=[self button:@"Open Workbench" action:@selector(browse:) x:296 width:160];
    self.workbench.keyEquivalent=@"\r";
    self.models.enabled=self.workbench.enabled=NO;
    [self.window center];
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
    NSURL *root=NSBundle.mainBundle.bundleURL.URLByDeletingLastPathComponent;
    self.instance=NSUUID.UUID.UUIDString;
    self.server=[NSTask new];
    self.server.executableURL=[root URLByAppendingPathComponent:@"runtime/python/bin/python3.12"];
    self.server.currentDirectoryURL=root;
    self.server.arguments=@[@"-I",@"-B",@"-u",[root URLByAppendingPathComponent:@"app.py"].path];
    NSMutableDictionary *env=[NSProcessInfo.processInfo.environment mutableCopy];
    env[@"GEOVIRA_INSTANCE"]=self.instance;
    env[@"HF_HUB_OFFLINE"]=@"1";
    self.server.environment=env;
    self.server.standardInput=[NSFileHandle fileHandleWithNullDevice];
    self.server.standardOutput=self.server.standardError=[NSFileHandle fileHandleWithNullDevice];
    __weak Launcher *owner=self;
    self.server.terminationHandler=^(NSTask *task){
        dispatch_async(dispatch_get_main_queue(), ^{
            if(!owner.quitting) [owner failed:@"Server stopped. Check port 7860 and make sure the project is downloaded. Quit and reopen GeoVIRA to retry."];
        });
    };
    NSError *error=nil;
    if(![self.server launchAndReturnError:&error]){
        [self failed:@"Cannot start the bundled Python. Keep GeoVIRA.app beside app.py, runtime and GeoVIRA_Web."];
        return;
    }
    [self check];
}
- (BOOL)applicationShouldHandleReopen:(NSApplication *)sender hasVisibleWindows:(BOOL)visible {
    [self.window makeKeyAndOrderFront:nil];
    return YES;
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender { return YES; }
- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)sender {
    self.quitting=YES;
    if(self.server.running){
        [self.server terminate];
        [self.server waitUntilExit];
    }
    return NSTerminateNow;
}
@end

int main(int argc,const char **argv) {
    @autoreleasepool {
        NSApplication *app=[NSApplication sharedApplication];
        __attribute__((objc_precise_lifetime)) Launcher *delegate=[Launcher new];
        app.delegate=delegate;
        [app run];
    }
    return 0;
}
