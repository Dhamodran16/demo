import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { useAuth } from '@/hooks/use-auth';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Settings, Users, MessageCircle, Briefcase, TrendingUp } from 'lucide-react';
import { Skeleton } from '@/components/ui/skeleton';

const AdminDashboard: React.FC = () => {
  const { user, logout } = useAuth();

  const userStatsQuery = useQuery({
    queryKey: ['/api/analytics', 'users'],
    enabled: !!user,
  });

  const connectionStatsQuery = useQuery({
    queryKey: ['/api/analytics', 'connections'],
    enabled: !!user,
  });

  const postStatsQuery = useQuery({
    queryKey: ['/api/analytics', 'posts'],
    enabled: !!user,
  });

  if (userStatsQuery.isLoading) {
    return (
      <div className="min-h-screen bg-slate-50">
        <div className="bg-orange-600 text-white p-6">
          <div className="max-w-7xl mx-auto flex justify-between items-center">
            <div className="flex items-center space-x-4">
              <div className="w-12 h-12 bg-white/20 rounded-lg flex items-center justify-center">
                <Settings className="text-white" size={24} />
              </div>
              <div>
                <h1 className="text-2xl font-bold">Administrator Dashboard</h1>
                <p className="text-orange-100">System Overview</p>
              </div>
            </div>
            <Button variant="outline" onClick={logout} data-testid="button-logout">
              Sign Out
            </Button>
          </div>
        </div>
        <div className="max-w-7xl mx-auto p-6">
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
            <Skeleton className="h-24 w-full" />
            <Skeleton className="h-24 w-full" />
            <Skeleton className="h-24 w-full" />
            <Skeleton className="h-24 w-full" />
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-50">
      <div className="bg-orange-600 text-white p-6">
        <div className="max-w-7xl mx-auto flex justify-between items-center">
          <div className="flex items-center space-x-4">
            <div className="w-12 h-12 bg-white/20 rounded-lg flex items-center justify-center">
              <Settings className="text-white" size={24} />
            </div>
            <div>
              <h1 className="text-2xl font-bold">Administrator Dashboard</h1>
              <p className="text-orange-100">System Overview</p>
            </div>
          </div>
          <Button variant="outline" onClick={logout} data-testid="button-logout">
            Sign Out
          </Button>
        </div>
      </div>

      <div className="max-w-7xl mx-auto p-6">
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
          <Card>
            <CardContent className="p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-slate-600 text-sm">Total Users</p>
                  <p className="text-2xl font-bold text-slate-900" data-testid="stat-total-users">
                    {userStatsQuery.data?.totalUsers || 0}
                  </p>
                </div>
                <div className="w-12 h-12 bg-blue-500/20 rounded-lg flex items-center justify-center">
                  <Users className="text-blue-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-slate-600 text-sm">Active Connections</p>
                  <p className="text-2xl font-bold text-slate-900" data-testid="stat-connections">
                    {connectionStatsQuery.data?.activeConnections || 0}
                  </p>
                </div>
                <div className="w-12 h-12 bg-green-500/20 rounded-lg flex items-center justify-center">
                  <MessageCircle className="text-green-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-slate-600 text-sm">Q&A Posts</p>
                  <p className="text-2xl font-bold text-slate-900" data-testid="stat-posts">
                    {postStatsQuery.data?.totalPosts || 0}
                  </p>
                </div>
                <div className="w-12 h-12 bg-purple-500/20 rounded-lg flex items-center justify-center">
                  <TrendingUp className="text-purple-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-slate-600 text-sm">Job Postings</p>
                  <p className="text-2xl font-bold text-slate-900" data-testid="stat-jobs">
                    {postStatsQuery.data?.jobs || 0}
                  </p>
                </div>
                <div className="w-12 h-12 bg-orange-500/20 rounded-lg flex items-center justify-center">
                  <Briefcase className="text-orange-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <Card>
            <CardHeader>
              <CardTitle>User Distribution</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                <div className="flex justify-between items-center">
                  <span className="text-slate-700">Students</span>
                  <span className="font-semibold" data-testid="stat-students">
                    {userStatsQuery.data?.students || 0}
                  </span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-700">Alumni</span>
                  <span className="font-semibold" data-testid="stat-alumni">
                    {userStatsQuery.data?.alumni || 0}
                  </span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-700">Faculty</span>
                  <span className="font-semibold" data-testid="stat-faculty">
                    {userStatsQuery.data?.faculty || 0}
                  </span>
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Platform Activity</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                <div className="flex justify-between items-center">
                  <span className="text-slate-700">Questions</span>
                  <span className="font-semibold">
                    {postStatsQuery.data?.questions || 0}
                  </span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-700">Events</span>
                  <span className="font-semibold">
                    {postStatsQuery.data?.events || 0}
                  </span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-700">Total Connections</span>
                  <span className="font-semibold">
                    {connectionStatsQuery.data?.totalConnections || 0}
                  </span>
                </div>
              </div>
            </CardContent>
          </Card>
        </div>

        <div className="mt-6">
          <Card>
            <CardHeader>
              <CardTitle>Admin Actions</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <Button variant="outline" data-testid="button-manage-users">
                  Manage Users
                </Button>
                <Button variant="outline" data-testid="button-moderate-content">
                  Moderate Content
                </Button>
                <Button variant="outline" data-testid="button-view-reports">
                  View Reports
                </Button>
                <Button variant="outline" data-testid="button-system-settings">
                  System Settings
                </Button>
                <Button variant="outline" data-testid="button-export-data">
                  Export Data
                </Button>
                <Button variant="outline" data-testid="button-send-announcements">
                  Send Announcements
                </Button>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
};

export default AdminDashboard;
