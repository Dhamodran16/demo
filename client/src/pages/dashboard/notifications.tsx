import React, { useState } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { useAuth } from '@/hooks/use-auth';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar';
import { Badge } from '@/components/ui/badge';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { 
  Bell,
  Heart,
  MessageCircle,
  UserPlus,
  Calendar,
  Briefcase,
  CheckCircle,
  Trash2,
  Settings,
  Filter
} from 'lucide-react';
import { queryClient, apiRequest } from '@/lib/queryClient';
import { useToast } from '@/hooks/use-toast';
import DashboardLayout from '@/components/dashboard/layout';

interface Notification {
  id: string;
  type: 'like' | 'comment' | 'connection' | 'event' | 'job' | 'general';
  title: string;
  message: string;
  read: boolean;
  createdAt: string;
  actionUrl?: string;
  sender?: {
    id: string;
    name: string;
    userType: string;
    avatar?: string;
  };
}

const NotificationsPage: React.FC = () => {
  const { user } = useAuth();
  const { toast } = useToast();
  const [activeTab, setActiveTab] = useState('all');

  // Mock notifications data
  const mockNotifications: Notification[] = [
    {
      id: '1',
      type: 'like',
      title: 'Post Liked',
      message: 'Rajesh Kumar liked your question about technical interviews',
      read: false,
      createdAt: '2024-01-15T10:30:00Z',
      actionUrl: '/dashboard/home',
      sender: {
        id: 'alumni1',
        name: 'Rajesh Kumar',
        userType: 'alumni'
      }
    },
    {
      id: '2',
      type: 'connection',
      title: 'New Connection Request',
      message: 'Priya Sharma wants to connect with you',
      read: false,
      createdAt: '2024-01-15T09:15:00Z',
      actionUrl: '/dashboard/connections',
      sender: {
        id: 'student1',
        name: 'Priya Sharma',
        userType: 'student'
      }
    },
    {
      id: '3',
      type: 'comment',
      title: 'New Comment',
      message: 'Dr. Meera Patel commented on your post about machine learning',
      read: true,
      createdAt: '2024-01-14T16:45:00Z',
      actionUrl: '/dashboard/home',
      sender: {
        id: 'faculty1',
        name: 'Dr. Meera Patel',
        userType: 'faculty'
      }
    },
    {
      id: '4',
      type: 'event',
      title: 'Event Reminder',
      message: 'Tech Talk: AI in Industry starts in 2 hours',
      read: false,
      createdAt: '2024-01-15T08:00:00Z',
      actionUrl: '/dashboard/events'
    },
    {
      id: '5',
      type: 'job',
      title: 'New Job Posting',
      message: 'Software Engineer position at Google matches your profile',
      read: true,
      createdAt: '2024-01-14T14:20:00Z',
      actionUrl: '/dashboard/jobs'
    },
    {
      id: '6',
      type: 'general',
      title: 'Welcome to Infranet!',
      message: 'Complete your profile to get better recommendations',
      read: true,
      createdAt: '2024-01-13T12:00:00Z',
      actionUrl: '/dashboard/profile'
    }
  ];

  // Mark notification as read mutation
  const markAsReadMutation = useMutation({
    mutationFn: async (notificationId: string) => {
      return apiRequest('PUT', `/api/notifications/${notificationId}/read`, {});
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['/api/notifications'] });
    },
    onError: () => {
      toast({
        title: "Error",
        description: "Failed to mark notification as read",
        variant: "destructive",
      });
    }
  });

  // Delete notification mutation
  const deleteNotificationMutation = useMutation({
    mutationFn: async (notificationId: string) => {
      return apiRequest('DELETE', `/api/notifications/${notificationId}`, {});
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['/api/notifications'] });
      toast({
        title: "Success",
        description: "Notification deleted",
      });
    },
    onError: () => {
      toast({
        title: "Error",
        description: "Failed to delete notification",
        variant: "destructive",
      });
    }
  });

  // Mark all as read mutation
  const markAllAsReadMutation = useMutation({
    mutationFn: async () => {
      return apiRequest('PUT', '/api/notifications/mark-all-read', {});
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['/api/notifications'] });
      toast({
        title: "Success",
        description: "All notifications marked as read",
      });
    },
    onError: () => {
      toast({
        title: "Error",
        description: "Failed to mark all notifications as read",
        variant: "destructive",
      });
    }
  });

  const getNotificationIcon = (type: string) => {
    switch (type) {
      case 'like': return <Heart className="text-red-500" size={20} />;
      case 'comment': return <MessageCircle className="text-blue-500" size={20} />;
      case 'connection': return <UserPlus className="text-green-500" size={20} />;
      case 'event': return <Calendar className="text-purple-500" size={20} />;
      case 'job': return <Briefcase className="text-orange-500" size={20} />;
      default: return <Bell className="text-slate-500" size={20} />;
    }
  };

  const getUserTypeColor = (userType: string) => {
    switch (userType) {
      case 'student': return 'from-blue-600 to-blue-700';
      case 'alumni': return 'from-green-600 to-green-700';
      case 'faculty': return 'from-orange-600 to-orange-700';
      default: return 'from-slate-600 to-slate-700';
    }
  };

  const formatTime = (dateString: string) => {
    const date = new Date(dateString);
    const now = new Date();
    const diffInHours = (now.getTime() - date.getTime()) / (1000 * 60 * 60);
    
    if (diffInHours < 1) {
      return 'Just now';
    } else if (diffInHours < 24) {
      return `${Math.floor(diffInHours)}h ago`;
    } else if (diffInHours < 168) {
      return `${Math.floor(diffInHours / 24)}d ago`;
    } else {
      return date.toLocaleDateString();
    }
  };

  const filteredNotifications = mockNotifications.filter(notification => {
    if (activeTab === 'all') return true;
    if (activeTab === 'unread') return !notification.read;
    return notification.type === activeTab;
  });

  const unreadCount = mockNotifications.filter(n => !n.read).length;

  const NotificationCard = ({ notification }: { notification: Notification }) => (
    <Card className={`hover:shadow-md transition-shadow ${!notification.read ? 'bg-blue-50 border-blue-200' : ''}`}>
      <CardContent className="p-4">
        <div className="flex items-start space-x-4">
          <div className="flex-shrink-0">
            {notification.sender ? (
              <Avatar className="h-12 w-12">
                <AvatarImage src={`https://api.dicebear.com/7.x/initials/svg?seed=${notification.sender.name}`} />
                <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor(notification.sender.userType)} text-white`}>
                  {notification.sender.name.split(' ').map(n => n[0]).join('')}
                </AvatarFallback>
              </Avatar>
            ) : (
              <div className="w-12 h-12 bg-slate-100 rounded-full flex items-center justify-center">
                {getNotificationIcon(notification.type)}
              </div>
            )}
          </div>
          
          <div className="flex-1 min-w-0">
            <div className="flex items-start justify-between">
              <div className="flex-1">
                <div className="flex items-center space-x-2 mb-1">
                  <h3 className="font-semibold text-slate-900">{notification.title}</h3>
                  {!notification.read && (
                    <div className="w-2 h-2 bg-blue-600 rounded-full"></div>
                  )}
                </div>
                <p className="text-slate-700 text-sm mb-2">{notification.message}</p>
                <div className="flex items-center space-x-4 text-xs text-slate-500">
                  <span>{formatTime(notification.createdAt)}</span>
                  {notification.sender && (
                    <Badge variant="secondary" className="text-xs">
                      {notification.sender.userType === 'faculty' ? 'Faculty' : notification.sender.userType}
                    </Badge>
                  )}
                </div>
              </div>
              
              <div className="flex items-center space-x-2 ml-4">
                {!notification.read && (
                  <Button
                    variant="ghost"
                    size="icon"
                    onClick={() => markAsReadMutation.mutate(notification.id)}
                    className="text-slate-400 hover:text-green-600"
                    data-testid={`mark-read-${notification.id}`}
                  >
                    <CheckCircle size={16} />
                  </Button>
                )}
                <Button
                  variant="ghost"
                  size="icon"
                  onClick={() => deleteNotificationMutation.mutate(notification.id)}
                  className="text-slate-400 hover:text-red-600"
                  data-testid={`delete-${notification.id}`}
                >
                  <Trash2 size={16} />
                </Button>
              </div>
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );

  return (
    <DashboardLayout>
      <div className="max-w-4xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
          <div>
            <h1 className="text-3xl font-bold text-slate-900 flex items-center space-x-2">
              <Bell size={28} />
              <span>Notifications</span>
              {unreadCount > 0 && (
                <Badge className="bg-red-500 text-white">
                  {unreadCount}
                </Badge>
              )}
            </h1>
            <p className="text-slate-600">Stay updated with your latest activities and connections</p>
          </div>
          
          <div className="flex space-x-2">
            {unreadCount > 0 && (
              <Button
                onClick={() => markAllAsReadMutation.mutate()}
                disabled={markAllAsReadMutation.isPending}
                variant="outline"
                data-testid="mark-all-read"
              >
                <CheckCircle className="mr-2" size={16} />
                Mark All Read
              </Button>
            )}
            <Button variant="outline" data-testid="notification-settings">
              <Settings className="mr-2" size={16} />
              Settings
            </Button>
          </div>
        </div>

        {/* Notification Filters */}
        <Tabs value={activeTab} onValueChange={setActiveTab} className="w-full">
          <TabsList className="grid w-full grid-cols-6">
            <TabsTrigger value="all" data-testid="tab-all">
              All ({mockNotifications.length})
            </TabsTrigger>
            <TabsTrigger value="unread" data-testid="tab-unread">
              Unread ({unreadCount})
            </TabsTrigger>
            <TabsTrigger value="like" data-testid="tab-likes">Likes</TabsTrigger>
            <TabsTrigger value="comment" data-testid="tab-comments">Comments</TabsTrigger>
            <TabsTrigger value="connection" data-testid="tab-connections">Connections</TabsTrigger>
            <TabsTrigger value="event" data-testid="tab-events">Events</TabsTrigger>
          </TabsList>

          <TabsContent value={activeTab} className="mt-6">
            {filteredNotifications.length === 0 ? (
              <Card>
                <CardContent className="p-12 text-center">
                  <Bell className="mx-auto h-16 w-16 text-slate-400 mb-4" />
                  <h3 className="text-lg font-semibold text-slate-900 mb-2">
                    {activeTab === 'unread' ? 'No unread notifications' : 'No notifications'}
                  </h3>
                  <p className="text-slate-600">
                    {activeTab === 'unread' 
                      ? "You're all caught up! Check back later for new updates."
                      : "When you receive notifications, they'll appear here."
                    }
                  </p>
                </CardContent>
              </Card>
            ) : (
              <div className="space-y-4">
                {filteredNotifications.map((notification) => (
                  <NotificationCard key={notification.id} notification={notification} />
                ))}
              </div>
            )}
          </TabsContent>
        </Tabs>

        {/* Notification Preferences */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center space-x-2">
              <Settings size={20} />
              <span>Notification Preferences</span>
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="flex items-center justify-between">
                <div>
                  <h4 className="font-medium text-slate-900">Post Interactions</h4>
                  <p className="text-sm text-slate-600">Likes, comments, and shares on your posts</p>
                </div>
                <input type="checkbox" defaultChecked className="rounded border-slate-300" />
              </div>
              
              <div className="flex items-center justify-between">
                <div>
                  <h4 className="font-medium text-slate-900">Connection Requests</h4>
                  <p className="text-sm text-slate-600">New connection requests and acceptances</p>
                </div>
                <input type="checkbox" defaultChecked className="rounded border-slate-300" />
              </div>
              
              <div className="flex items-center justify-between">
                <div>
                  <h4 className="font-medium text-slate-900">Event Updates</h4>
                  <p className="text-sm text-slate-600">New events and event reminders</p>
                </div>
                <input type="checkbox" defaultChecked className="rounded border-slate-300" />
              </div>
              
              <div className="flex items-center justify-between">
                <div>
                  <h4 className="font-medium text-slate-900">Job Alerts</h4>
                  <p className="text-sm text-slate-600">New job postings matching your profile</p>
                </div>
                <input type="checkbox" defaultChecked className="rounded border-slate-300" />
              </div>
            </div>
            
            <div className="pt-4 border-t border-slate-200">
              <Button className="bg-gradient-to-r from-blue-600 to-green-600 text-white hover:from-blue-700 hover:to-green-700">
                Save Preferences
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>
    </DashboardLayout>
  );
};

export default NotificationsPage;