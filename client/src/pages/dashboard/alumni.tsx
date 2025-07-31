import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { useAuth } from '@/hooks/use-auth';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Briefcase, Users, MessageCircle, TrendingUp } from 'lucide-react';
import { Skeleton } from '@/components/ui/skeleton';

const AlumniDashboard: React.FC = () => {
  const { user, logout } = useAuth();

  const postsQuery = useQuery({
    queryKey: ['/api/posts', 'my'],
    enabled: !!user,
  });

  const connectionsQuery = useQuery({
    queryKey: ['/api/connections'],
    enabled: !!user,
  });

  const pendingConnectionsQuery = useQuery({
    queryKey: ['/api/connections', 'pending'],
    enabled: !!user,
  });

  if (postsQuery.isLoading) {
    return (
      <div className="min-h-screen bg-slate-50">
        <div className="bg-green-600 text-white p-6">
          <div className="max-w-7xl mx-auto flex justify-between items-center">
            <div className="flex items-center space-x-4">
              <div className="w-12 h-12 bg-white/20 rounded-lg flex items-center justify-center">
                <Briefcase className="text-white" size={24} />
              </div>
              <div>
                <h1 className="text-2xl font-bold">Alumni Dashboard</h1>
                <p className="text-green-100">Welcome back, {user?.firstName}</p>
              </div>
            </div>
            <Button variant="outline" onClick={logout} data-testid="button-logout">
              Sign Out
            </Button>
          </div>
        </div>
        <div className="max-w-7xl mx-auto p-6">
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <div className="lg:col-span-2 space-y-6">
              <Skeleton className="h-48 w-full" />
            </div>
            <div className="space-y-6">
              <Skeleton className="h-32 w-full" />
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-50">
      <div className="bg-green-600 text-white p-6">
        <div className="max-w-7xl mx-auto flex justify-between items-center">
          <div className="flex items-center space-x-4">
            <div className="w-12 h-12 bg-white/20 rounded-lg flex items-center justify-center">
              <Briefcase className="text-white" size={24} />
            </div>
            <div>
              <h1 className="text-2xl font-bold">Alumni Dashboard</h1>
              <p className="text-green-100">Welcome back, {user?.firstName}</p>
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
                  <p className="text-slate-600 text-sm">Active Mentees</p>
                  <p className="text-2xl font-bold text-slate-900">{connectionsQuery.data?.length || 0}</p>
                </div>
                <div className="w-12 h-12 bg-green-500/20 rounded-lg flex items-center justify-center">
                  <Users className="text-green-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-slate-600 text-sm">Pending Requests</p>
                  <p className="text-2xl font-bold text-slate-900">{pendingConnectionsQuery.data?.length || 0}</p>
                </div>
                <div className="w-12 h-12 bg-orange-500/20 rounded-lg flex items-center justify-center">
                  <MessageCircle className="text-orange-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-slate-600 text-sm">Posts Shared</p>
                  <p className="text-2xl font-bold text-slate-900">{postsQuery.data?.length || 0}</p>
                </div>
                <div className="w-12 h-12 bg-blue-500/20 rounded-lg flex items-center justify-center">
                  <TrendingUp className="text-blue-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-slate-600 text-sm">Job Posts</p>
                  <p className="text-2xl font-bold text-slate-900">0</p>
                </div>
                <div className="w-12 h-12 bg-purple-500/20 rounded-lg flex items-center justify-center">
                  <Briefcase className="text-purple-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 space-y-6">
            <Card>
              <CardHeader>
                <CardTitle>Mentorship Activity</CardTitle>
              </CardHeader>
              <CardContent>
                {connectionsQuery.data?.length === 0 ? (
                  <div className="text-center py-8">
                    <Users className="mx-auto h-12 w-12 text-slate-400 mb-4" />
                    <p className="text-slate-600">No active mentorships yet.</p>
                    <p className="text-sm text-slate-500">Start mentoring students to make an impact!</p>
                  </div>
                ) : (
                  <div className="space-y-4">
                    {connectionsQuery.data?.map((connection: any) => (
                      <div key={connection.id} className="flex justify-between items-center p-4 bg-green-50 rounded-lg">
                        <div>
                          <h4 className="font-medium text-slate-900">Student Connection</h4>
                          <p className="text-slate-600 text-sm">Active mentorship</p>
                        </div>
                        <Button size="sm" variant="outline">
                          View Profile
                        </Button>
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Recent Posts</CardTitle>
              </CardHeader>
              <CardContent>
                {postsQuery.data?.length === 0 ? (
                  <div className="text-center py-6">
                    <TrendingUp className="mx-auto h-8 w-8 text-slate-400 mb-2" />
                    <p className="text-slate-600 text-sm">No posts yet</p>
                    <Button className="mt-2" size="sm" data-testid="button-create-post">
                      Create Post
                    </Button>
                  </div>
                ) : (
                  <div className="space-y-4">
                    {postsQuery.data?.map((post: any) => (
                      <div key={post.id} className="border-l-4 border-green-600 pl-4">
                        <h4 className="font-medium text-slate-900">{post.title}</h4>
                        <p className="text-slate-600 text-sm">{post.type} • {new Date(post.createdAt).toLocaleDateString()}</p>
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          <div className="space-y-6">
            <Card>
              <CardHeader>
                <CardTitle>Pending Connection Requests</CardTitle>
              </CardHeader>
              <CardContent>
                {pendingConnectionsQuery.data?.length === 0 ? (
                  <div className="text-center py-6">
                    <MessageCircle className="mx-auto h-8 w-8 text-slate-400 mb-2" />
                    <p className="text-slate-600 text-sm">No pending requests</p>
                  </div>
                ) : (
                  <div className="space-y-3">
                    {pendingConnectionsQuery.data?.map((connection: any) => (
                      <div key={connection.id} className="p-3 border border-slate-200 rounded-lg">
                        <p className="font-medium text-slate-900">Student Request</p>
                        <p className="text-sm text-slate-600 mb-2">Wants to connect</p>
                        <div className="flex space-x-2">
                          <Button size="sm" className="bg-green-600 hover:bg-green-700">
                            Accept
                          </Button>
                          <Button size="sm" variant="outline">
                            Decline
                          </Button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Quick Actions</CardTitle>
              </CardHeader>
              <CardContent className="space-y-3">
                <Button className="w-full" variant="outline" data-testid="button-post-job">
                  Post Job Opening
                </Button>
                <Button className="w-full" variant="outline" data-testid="button-share-experience">
                  Share Experience
                </Button>
                <Button className="w-full" variant="outline" data-testid="button-host-event">
                  Host Event
                </Button>
              </CardContent>
            </Card>
          </div>
        </div>
      </div>
    </div>
  );
};

export default AlumniDashboard;
