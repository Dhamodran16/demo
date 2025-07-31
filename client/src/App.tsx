import { Switch, Route } from "wouter";
import { queryClient } from "./lib/queryClient";
import { QueryClientProvider } from "@tanstack/react-query";
import { Toaster } from "@/components/ui/toaster";
import { TooltipProvider } from "@/components/ui/tooltip";
import { AuthProvider } from "@/hooks/use-auth";
import NotFound from "@/pages/not-found";
import Landing from "@/pages/landing";
import Auth from "@/pages/auth";
// Legacy dashboard routes for backward compatibility
import StudentDashboard from "@/pages/dashboard/student";
import AlumniDashboard from "@/pages/dashboard/alumni";
import AdminDashboard from "@/pages/dashboard/admin";
// New comprehensive dashboard pages
import HomePage from "@/pages/dashboard/home";
import ExplorePage from "@/pages/dashboard/explore";
import SearchPage from "@/pages/dashboard/search";
import MessagesPage from "@/pages/dashboard/messages";
import NotificationsPage from "@/pages/dashboard/notifications";
import ProfilePage from "@/pages/dashboard/profile";
import CreatePostPage from "@/pages/dashboard/create";

function Router() {
  return (
    <Switch>
      <Route path="/" component={Landing} />
      <Route path="/auth/:mode?" component={Auth} />
      
      {/* New Dashboard Routes */}
      <Route path="/dashboard/home" component={HomePage} />
      <Route path="/dashboard/explore" component={ExplorePage} />
      <Route path="/dashboard/search" component={SearchPage} />
      <Route path="/dashboard/messages" component={MessagesPage} />
      <Route path="/dashboard/notifications" component={NotificationsPage} />
      <Route path="/dashboard/profile" component={ProfilePage} />
      <Route path="/dashboard/create" component={CreatePostPage} />
      
      {/* Legacy Dashboard Routes - Redirect to new home */}
      <Route path="/dashboard/student" component={HomePage} />
      <Route path="/dashboard/alumni" component={HomePage} />
      <Route path="/dashboard/admin" component={HomePage} />
      
      <Route component={NotFound} />
    </Switch>
  );
}

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <TooltipProvider>
          <Toaster />
          <Router />
        </TooltipProvider>
      </AuthProvider>
    </QueryClientProvider>
  );
}

export default App;
