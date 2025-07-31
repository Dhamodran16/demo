import React, { useState } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { useAuth } from '@/hooks/use-auth';
import { Card, CardContent, CardHeader } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar';
import { Badge } from '@/components/ui/badge';
import { Textarea } from '@/components/ui/textarea';
import { Separator } from '@/components/ui/separator';
import { 
  Heart, 
  MessageCircle, 
  Share, 
  Bookmark, 
  MoreHorizontal, 
  MapPin,
  Calendar,
  Briefcase,
  Send,
  Image as ImageIcon,
  Video,
  Users
} from 'lucide-react';
import { queryClient, apiRequest } from '@/lib/queryClient';
import { useToast } from '@/hooks/use-toast';
import DashboardLayout from '@/components/dashboard/layout';

interface Post {
  id: string;
  authorId: string;
  title: string;
  content: string;
  type: string;
  tags: string[] | null;
  likes: number | null;
  createdAt: string;
  author?: {
    firstName: string;
    lastName: string;
    userType: string;
    email: string;
  };
  isLiked?: boolean;
  isSaved?: boolean;
  comments?: Comment[];
}

interface Comment {
  id: string;
  postId: string;
  authorId: string;
  content: string;
  createdAt: string;
  author?: {
    firstName: string;
    lastName: string;
  };
}

const HomePage: React.FC = () => {
  const { user } = useAuth();
  const { toast } = useToast();
  const [newComment, setNewComment] = useState<{ [key: string]: string }>({});
  const [showComments, setShowComments] = useState<{ [key: string]: boolean }>({});

  // Fetch posts
  const postsQuery = useQuery({
    queryKey: ['/api/posts'],
    enabled: !!user,
  });

  // Like post mutation
  const likeMutation = useMutation({
    mutationFn: async (postId: string) => {
      return apiRequest('POST', `/api/posts/${postId}/like`, {});
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['/api/posts'] });
    },
    onError: () => {
      toast({
        title: "Error",
        description: "Failed to like post",
        variant: "destructive",
      });
    }
  });

  // Save post mutation
  const saveMutation = useMutation({
    mutationFn: async (postId: string) => {
      return apiRequest('POST', `/api/posts/${postId}/save`, {});
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['/api/posts'] });
      toast({
        title: "Success",
        description: "Post saved to your collection",
      });
    },
    onError: () => {
      toast({
        title: "Error",
        description: "Failed to save post",
        variant: "destructive",
      });
    }
  });

  // Comment mutation
  const commentMutation = useMutation({
    mutationFn: async ({ postId, content }: { postId: string; content: string }) => {
      return apiRequest('POST', `/api/posts/${postId}/comments`, { content });
    },
    onSuccess: (_, variables) => {
      queryClient.invalidateQueries({ queryKey: ['/api/posts'] });
      setNewComment({ ...newComment, [variables.postId]: '' });
      toast({
        title: "Success",
        description: "Comment added successfully",
      });
    },
    onError: () => {
      toast({
        title: "Error",
        description: "Failed to add comment",
        variant: "destructive",
      });
    }
  });

  const handleLike = (postId: string) => {
    likeMutation.mutate(postId);
  };

  const handleSave = (postId: string) => {
    saveMutation.mutate(postId);
  };

  const handleComment = (postId: string) => {
    const content = newComment[postId]?.trim();
    if (content) {
      commentMutation.mutate({ postId, content });
    }
  };

  const getPostTypeIcon = (type: string) => {
    switch (type) {
      case 'job': return <Briefcase className="text-blue-600" size={16} />;
      case 'event': return <Calendar className="text-green-600" size={16} />;
      case 'question': return <MessageCircle className="text-orange-600" size={16} />;
      default: return <Users className="text-purple-600" size={16} />;
    }
  };

  const getPostTypeColor = (type: string) => {
    switch (type) {
      case 'job': return 'bg-blue-100 text-blue-800';
      case 'event': return 'bg-green-100 text-green-800';
      case 'question': return 'bg-orange-100 text-orange-800';
      default: return 'bg-purple-100 text-purple-800';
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

  if (postsQuery.isLoading) {
    return (
      <DashboardLayout>
        <div className="max-w-2xl mx-auto space-y-6">
          {[...Array(3)].map((_, i) => (
            <Card key={i} className="animate-pulse">
              <CardHeader>
                <div className="flex items-start space-x-3">
                  <div className="w-12 h-12 bg-slate-200 rounded-full"></div>
                  <div className="flex-1 space-y-2">
                    <div className="h-4 bg-slate-200 rounded w-1/4"></div>
                    <div className="h-3 bg-slate-200 rounded w-1/3"></div>
                  </div>
                </div>
              </CardHeader>
              <CardContent>
                <div className="space-y-3">
                  <div className="h-4 bg-slate-200 rounded"></div>
                  <div className="h-4 bg-slate-200 rounded w-3/4"></div>
                  <div className="h-32 bg-slate-200 rounded"></div>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      </DashboardLayout>
    );
  }

  const posts = (postsQuery.data || []) as Post[];

  return (
    <DashboardLayout>
      <div className="max-w-2xl mx-auto space-y-6">
        {/* Welcome Message */}
        <Card className="bg-gradient-to-r from-blue-50 to-green-50 border-0">
          <CardContent className="p-6">
            <div className="flex items-center space-x-4">
              <Avatar className="h-12 w-12">
                <AvatarImage src={user?.firstName ? `https://api.dicebear.com/7.x/initials/svg?seed=${user.firstName} ${user.lastName}` : undefined} />
                <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor(user?.userType || '')} text-white`}>
                  {user?.firstName?.[0]}{user?.lastName?.[0]}
                </AvatarFallback>
              </Avatar>
              <div>
                <h2 className="text-xl font-semibold text-slate-900">
                  Welcome back, {user?.firstName}!
                </h2>
                <p className="text-slate-600">
                  {user?.userType === 'student' && "Discover opportunities and connect with alumni"}
                  {user?.userType === 'alumni' && "Share your knowledge and mentor students"}
                  {user?.userType === 'faculty' && "Manage the platform and engage with the community"}
                </p>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Posts Feed */}
        {posts.length === 0 ? (
          <Card>
            <CardContent className="p-12 text-center">
              <Users className="mx-auto h-16 w-16 text-slate-400 mb-4" />
              <h3 className="text-lg font-semibold text-slate-900 mb-2">No posts yet</h3>
              <p className="text-slate-600 mb-6">
                Be the first to share something with the community!
              </p>
              {(user?.userType === 'alumni' || user?.userType === 'faculty') && (
                <Button className="bg-gradient-to-r from-blue-600 to-green-600 text-white">
                  Create Your First Post
                </Button>
              )}
            </CardContent>
          </Card>
        ) : (
          posts.map((post) => (
            <Card key={post.id} className="hover:shadow-md transition-shadow">
              <CardHeader className="pb-3">
                <div className="flex items-start justify-between">
                  <div className="flex items-start space-x-3">
                    <Avatar className="h-12 w-12">
                      <AvatarImage src={post.author?.firstName ? `https://api.dicebear.com/7.x/initials/svg?seed=${post.author.firstName} ${post.author.lastName}` : undefined} />
                      <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor(post.author?.userType || '')} text-white`}>
                        {post.author?.firstName?.[0]}{post.author?.lastName?.[0]}
                      </AvatarFallback>
                    </Avatar>
                    <div className="flex-1">
                      <div className="flex items-center space-x-2">
                        <h3 className="font-semibold text-slate-900">
                          {post.author?.firstName} {post.author?.lastName}
                        </h3>
                        <Badge variant="secondary" className="text-xs">
                          {post.author?.userType === 'faculty' ? 'Admin' : post.author?.userType}
                        </Badge>
                      </div>
                      <div className="flex items-center space-x-2 mt-1">
                        <span className="text-sm text-slate-600">
                          {new Date(post.createdAt).toLocaleDateString()}
                        </span>
                        <Badge className={`text-xs ${getPostTypeColor(post.type)}`}>
                          <div className="flex items-center space-x-1">
                            {getPostTypeIcon(post.type)}
                            <span className="capitalize">{post.type}</span>
                          </div>
                        </Badge>
                      </div>
                    </div>
                  </div>
                  <Button variant="ghost" size="icon">
                    <MoreHorizontal size={16} />
                  </Button>
                </div>
              </CardHeader>

              <CardContent className="pt-0">
                <div className="space-y-4">
                  <div>
                    <h4 className="font-semibold text-slate-900 mb-2">{post.title}</h4>
                    <p className="text-slate-700 leading-relaxed">{post.content}</p>
                  </div>

                  {post.tags && post.tags.length > 0 && (
                    <div className="flex flex-wrap gap-2">
                      {post.tags.map((tag, index) => (
                        <Badge key={index} variant="outline" className="text-xs">
                          #{tag}
                        </Badge>
                      ))}
                    </div>
                  )}

                  {/* Post Actions */}
                  <div className="flex items-center justify-between pt-4 border-t border-slate-100">
                    <div className="flex items-center space-x-6">
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => handleLike(post.id)}
                        className={`text-slate-600 hover:text-red-600 ${post.isLiked ? 'text-red-600' : ''}`}
                        data-testid={`like-post-${post.id}`}
                      >
                        <Heart className={`mr-2 ${post.isLiked ? 'fill-current' : ''}`} size={16} />
                        {post.likes || 0}
                      </Button>
                      
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() => setShowComments({ ...showComments, [post.id]: !showComments[post.id] })}
                        className="text-slate-600 hover:text-blue-600"
                        data-testid={`comment-post-${post.id}`}
                      >
                        <MessageCircle className="mr-2" size={16} />
                        {post.comments?.length || 0}
                      </Button>
                      
                      <Button
                        variant="ghost"
                        size="sm"
                        className="text-slate-600 hover:text-green-600"
                        data-testid={`share-post-${post.id}`}
                      >
                        <Share className="mr-2" size={16} />
                        Share
                      </Button>
                    </div>
                    
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => handleSave(post.id)}
                      className={`text-slate-600 hover:text-yellow-600 ${post.isSaved ? 'text-yellow-600' : ''}`}
                      data-testid={`save-post-${post.id}`}
                    >
                      <Bookmark className={`${post.isSaved ? 'fill-current' : ''}`} size={16} />
                    </Button>
                  </div>

                  {/* Comments Section */}
                  {showComments[post.id] && (
                    <div className="space-y-4 pt-4 border-t border-slate-100">
                      {/* Add Comment */}
                      <div className="flex space-x-3">
                        <Avatar className="h-8 w-8">
                          <AvatarImage src={user?.firstName ? `https://api.dicebear.com/7.x/initials/svg?seed=${user.firstName} ${user.lastName}` : undefined} />
                          <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor(user?.userType || '')} text-white text-xs`}>
                            {user?.firstName?.[0]}{user?.lastName?.[0]}
                          </AvatarFallback>
                        </Avatar>
                        <div className="flex-1 flex space-x-2">
                          <Textarea
                            placeholder="Write a comment..."
                            value={newComment[post.id] || ''}
                            onChange={(e) => setNewComment({ ...newComment, [post.id]: e.target.value })}
                            className="min-h-[40px] resize-none"
                            data-testid={`comment-input-${post.id}`}
                          />
                          <Button
                            size="icon"
                            onClick={() => handleComment(post.id)}
                            disabled={!newComment[post.id]?.trim() || commentMutation.isPending}
                            className="shrink-0"
                            data-testid={`comment-submit-${post.id}`}
                          >
                            <Send size={16} />
                          </Button>
                        </div>
                      </div>

                      {/* Comments List */}
                      <div className="space-y-3">
                        {post.comments?.map((comment) => (
                          <div key={comment.id} className="flex space-x-3">
                            <Avatar className="h-8 w-8">
                              <AvatarFallback className="bg-slate-100 text-slate-600 text-xs">
                                {comment.author?.firstName?.[0]}{comment.author?.lastName?.[0]}
                              </AvatarFallback>
                            </Avatar>
                            <div className="flex-1 bg-slate-50 rounded-lg p-3">
                              <div className="flex items-center space-x-2 mb-1">
                                <span className="font-medium text-sm text-slate-900">
                                  {comment.author?.firstName} {comment.author?.lastName}
                                </span>
                                <span className="text-xs text-slate-500">
                                  {new Date(comment.createdAt).toLocaleDateString()}
                                </span>
                              </div>
                              <p className="text-sm text-slate-700">{comment.content}</p>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </CardContent>
            </Card>
          ))
        )}
      </div>
    </DashboardLayout>
  );
};

export default HomePage;