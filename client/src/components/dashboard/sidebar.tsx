import React from 'react';
import { Link, useLocation } from 'wouter';
import { Button } from '@/components/ui/button';
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar';
import { useAuth } from '@/hooks/use-auth';
import {
  Home,
  Search,
  Compass,
  MessageCircle,
  Bell,
  User,
  PlusSquare,
  Settings,
  LogOut,
  Network,
  Users,
  Briefcase,
  Calendar,
  BarChart3
} from 'lucide-react';

const Sidebar: React.FC = () => {
  const [location] = useLocation();
  const { user, logout } = useAuth();

  const getNavItems = () => {
    const commonItems = [
      { icon: Home, label: 'Home', path: '/dashboard/home' },
      { icon: Compass, label: 'Explore', path: '/dashboard/explore' },
      { icon: Search, label: 'Search', path: '/dashboard/search' },
      { icon: MessageCircle, label: 'Messages', path: '/dashboard/messages' },
      { icon: Bell, label: 'Notifications', path: '/dashboard/notifications' },
      { icon: User, label: 'Profile', path: '/dashboard/profile' },
    ];

    // Role-specific items
    if (user?.userType === 'alumni' || user?.userType === 'faculty') {
      commonItems.splice(5, 0, { icon: PlusSquare, label: 'Create Post', path: '/dashboard/create' });
    }

    if (user?.userType === 'alumni') {
      commonItems.push(
        { icon: Users, label: 'Mentorship', path: '/dashboard/mentorship' },
        { icon: Briefcase, label: 'Job Board', path: '/dashboard/jobs' }
      );
    }

    if (user?.userType === 'faculty') {
      commonItems.push(
        { icon: BarChart3, label: 'Analytics', path: '/dashboard/analytics' },
        { icon: Settings, label: 'Management', path: '/dashboard/management' },
        { icon: Calendar, label: 'Events', path: '/dashboard/events' }
      );
    }

    return commonItems;
  };

  const navItems = getNavItems();

  const isActive = (path: string) => {
    return location === path || location.startsWith(path + '/');
  };

  const getUserTypeColor = () => {
    switch (user?.userType) {
      case 'student': return 'from-blue-600 to-blue-700';
      case 'alumni': return 'from-green-600 to-green-700';
      case 'faculty': return 'from-orange-600 to-orange-700';
      default: return 'from-slate-600 to-slate-700';
    }
  };

  const getUserTypeLabel = () => {
    switch (user?.userType) {
      case 'student': return 'Student';
      case 'alumni': return 'Alumni';
      case 'faculty': return 'Administrator';
      default: return 'User';
    }
  };

  return (
    <div className="fixed left-0 top-0 h-full w-64 bg-white border-r border-slate-200 z-40 flex flex-col">
      {/* Logo */}
      <div className="p-6 border-b border-slate-200">
        <div className="flex items-center space-x-3">
          <div className={`w-10 h-10 bg-gradient-to-r ${getUserTypeColor()} rounded-lg flex items-center justify-center`}>
            <Network className="text-white" size={20} />
          </div>
          <div>
            <span className="text-xl font-bold text-slate-900">Infranet</span>
            <p className="text-xs text-slate-500">{getUserTypeLabel()}</p>
          </div>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 p-4 space-y-2">
        {navItems.map((item) => (
          <Link key={item.path} href={item.path}>
            <Button
              variant={isActive(item.path) ? "default" : "ghost"}
              className={`w-full justify-start text-left ${
                isActive(item.path) 
                  ? `bg-gradient-to-r ${getUserTypeColor()} text-white hover:opacity-90` 
                  : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
              }`}
              data-testid={`nav-${item.label.toLowerCase().replace(' ', '-')}`}
            >
              <item.icon className="mr-3" size={20} />
              {item.label}
            </Button>
          </Link>
        ))}
      </nav>

      {/* User Profile & Logout */}
      <div className="p-4 border-t border-slate-200 space-y-3">
        <Link href="/dashboard/profile">
          <div className="flex items-center space-x-3 p-2 rounded-lg hover:bg-slate-50 cursor-pointer">
            <Avatar>
              <AvatarImage src={user?.firstName ? `https://api.dicebear.com/7.x/initials/svg?seed=${user.firstName} ${user.lastName}` : undefined} />
              <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor()} text-white`}>
                {user?.firstName?.[0]}{user?.lastName?.[0]}
              </AvatarFallback>
            </Avatar>
            <div className="flex-1 min-w-0">
              <p className="text-sm font-medium text-slate-900 truncate">
                {user?.firstName} {user?.lastName}
              </p>
              <p className="text-xs text-slate-500 truncate">{user?.email}</p>
            </div>
          </div>
        </Link>
        
        <Button
          variant="ghost"
          className="w-full justify-start text-slate-600 hover:text-red-600 hover:bg-red-50"
          onClick={logout}
          data-testid="sidebar-logout"
        >
          <LogOut className="mr-3" size={20} />
          Sign Out
        </Button>
      </div>
    </div>
  );
};

export default Sidebar;