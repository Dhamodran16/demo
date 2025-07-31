import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { useAuth } from '@/hooks/use-auth';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { GraduationCap, MessageCircle, Users, Briefcase } from 'lucide-react';
import { Skeleton } from '@/components/ui/skeleton';

const StudentDashboard: React.FC = () => {
  const { user, logout } = useAuth();

  const postsQuery = useQuery({
    queryKey: ['/api/posts'],
    enabled: !!user,
  });

  const connectionsQuery = useQuery({
    queryKey: ['/api/connections'],
    enabled: !!user,
  });

  if (postsQuery.isLoading) {
    return (
      <div className="min-h-screen bg-slate-50">
        <div className="bg-blue-600 text-white p-6">
          <div className="max-w-7xl mx-auto flex justify-between items-center">
            <div className="flex items-center space-x-4">
              <div className="w-12 h-12 bg-white/20 rounded-lg flex items-center justify-center">
                <GraduationCap className="text-white" size={24} />
              </div>
              <div>
                <h1 className="text-2xl font-bold">Student Dashboard</h1>
                <p className="text-blue-100">Welcome back, {user?.firstName}</p>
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
      <div className="bg-blue-600 text-white p-6">
        <div className="max-w-7xl mx-auto flex justify-between items-center">
          <div className="flex items-center space-x-4">
            <div className="w-12 h-12 bg-white/20 rounded-lg flex items-center justify-center">
              <GraduationCap className="text-white" size={24} />
            </div>
            <div>
              <h1 className="text-2xl font-bold">Student Dashboard</h1>
              <p className="text-blue-100">Welcome back, {user?.firstName}</p>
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
                  <p className="text-slate-600 text-sm">Questions Asked</p>
                  <p className="text-2xl font-bold text-slate-900">0</p>
                </div>
                <div className="w-12 h-12 bg-blue-500/20 rounded-lg flex items-center justify-center">
                  <MessageCircle className="text-blue-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-slate-600 text-sm">Connections</p>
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
                  <p className="text-slate-600 text-sm">Job Applications</p>
                  <p className="text-2xl font-bold text-slate-900">0</p>
                </div>
                <div className="w-12 h-12 bg-orange-500/20 rounded-lg flex items-center justify-center">
                  <Briefcase className="text-orange-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-slate-600 text-sm">Profile Views</p>
                  <p className="text-2xl font-bold text-slate-900">0</p>
                </div>
                <div className="w-12 h-12 bg-purple-500/20 rounded-lg flex items-center justify-center">
                  <GraduationCap className="text-purple-600" size={20} />
                </div>
              </div>
            </CardContent>
          </Card>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 space-y-6">
            <Card>
              <CardHeader>
                <CardTitle>Recent Q&A Activity</CardTitle>
              </CardHeader>
              <CardContent>
                {postsQuery.data?.length === 0 ? (
                  <div className="text-center py-8">
                    <MessageCircle className="mx-auto h-12 w-12 text-slate-400 mb-4" />
                    <p className="text-slate-600">No recent activity yet.</p>
                    <p className="text-sm text-slate-500">Start by asking a question or connecting with alumni!</p>
                  </div>
                ) : (
                  <div className="space-y-4">
                    {postsQuery.data?.slice(0, 5).map((post: any) => (
                      <div key={post.id} className="border-l-4 border-blue-600 pl-4">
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
                <CardTitle>Your Mentors</CardTitle>
              </CardHeader>
              <CardContent>
                {connectionsQuery.data?.length === 0 ? (
                  <div className="text-center py-6">
                    <Users className="mx-auto h-8 w-8 text-slate-400 mb-2" />
                    <p className="text-slate-600 text-sm">No mentors yet</p>
                    <Button className="mt-2" size="sm">Find Mentors</Button>
                  </div>
                ) : (
                  <div className="space-y-3">
                    {connectionsQuery.data?.map((connection: any) => (
                      <div key={connection.id} className="flex items-center space-x-3">
                        <div className="w-10 h-10 bg-green-600 rounded-full flex items-center justify-center">
                          <span className="text-white text-sm font-semibold">A</span>
                        </div>
                        <div>
                          <p className="font-medium text-slate-900">Alumni Mentor</p>
                          <p className="text-sm text-slate-600">Connected</p>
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
                <Button className="w-full" variant="outline" data-testid="button-ask-question">
                  Ask a Question
                </Button>
                <Button className="w-full" variant="outline" data-testid="button-find-mentors">
                  Find Mentors
                </Button>
                <Button className="w-full" variant="outline" data-testid="button-browse-jobs">
                  Browse Jobs
                </Button>
              </CardContent>
            </Card>
          </div>
        </div>
      </div>
    </div>
  );
};

export default StudentDashboard;
