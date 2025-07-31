import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useAuth } from '@/hooks/use-auth';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Badge } from '@/components/ui/badge';
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { 
  Search, 
  Filter, 
  Calendar, 
  Briefcase, 
  MessageCircle, 
  Users, 
  MapPin,
  Heart,
  Bookmark,
  Share,
  Image as ImageIcon,
  Video,
  FileText
} from 'lucide-react';
import DashboardLayout from '@/components/dashboard/layout';

const ExplorePage: React.FC = () => {
  const { user } = useAuth();
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedCategory, setSelectedCategory] = useState('all');
  const [selectedType, setSelectedType] = useState('all');

  // Fetch all posts for explore
  const postsQuery = useQuery({
    queryKey: ['/api/posts', 'explore', selectedCategory, selectedType, searchQuery],
    enabled: !!user,
  });

  // Mock data for demonstration - in real app this would come from API
  const exploreData = {
    trending: [
      {
        id: '1',
        title: 'Software Engineering Internship at Tech Corp',
        type: 'job',
        author: 'John Alumni',
        userType: 'alumni',
        likes: 24,
        comments: 8,
        tags: ['internship', 'software', 'tech'],
        createdAt: '2024-01-15',
        image: null
      },
      {
        id: '2',
        title: 'Career Fair 2024 - Meet Industry Leaders',
        type: 'event',
        author: 'Admin Faculty',
        userType: 'faculty',
        likes: 67,
        comments: 23,
        tags: ['career', 'networking', 'event'],
        createdAt: '2024-01-14',
        image: 'https://images.unsplash.com/photo-1559136555-9303baea8ebd?w=400&h=300&fit=crop'
      },
      {
        id: '3',
        title: 'How to ace your technical interviews?',
        type: 'question',
        author: 'Current Student',
        userType: 'student',
        likes: 45,
        comments: 31,
        tags: ['interview', 'technical', 'advice'],
        createdAt: '2024-01-13',
        image: null
      }
    ],
    recent: [
      {
        id: '4',
        title: 'Machine Learning Workshop Next Week',
        type: 'event',
        author: 'Dr. Professor',
        userType: 'faculty',
        likes: 12,
        comments: 5,
        tags: ['ml', 'workshop', 'learning'],
        createdAt: '2024-01-12',
        image: null
      }
    ]
  };

  const getPostTypeIcon = (type: string) => {
    switch (type) {
      case 'job': return <Briefcase className="text-blue-600" size={16} />;
      case 'event': return <Calendar className="text-green-600" size={16} />;
      case 'question': return <MessageCircle className="text-orange-600" size={16} />;
      case 'image': return <ImageIcon className="text-purple-600" size={16} />;
      case 'video': return <Video className="text-red-600" size={16} />;
      default: return <FileText className="text-slate-600" size={16} />;
    }
  };

  const getPostTypeColor = (type: string) => {
    switch (type) {
      case 'job': return 'bg-blue-100 text-blue-800';
      case 'event': return 'bg-green-100 text-green-800';
      case 'question': return 'bg-orange-100 text-orange-800';
      case 'image': return 'bg-purple-100 text-purple-800';
      case 'video': return 'bg-red-100 text-red-800';
      default: return 'bg-slate-100 text-slate-800';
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

  const PostCard = ({ post }: { post: any }) => (
    <Card className="hover:shadow-md transition-shadow cursor-pointer" data-testid={`post-card-${post.id}`}>
      {post.image && (
        <div className="aspect-video bg-slate-100 rounded-t-lg overflow-hidden">
          <img 
            src={post.image} 
            alt={post.title}
            className="w-full h-full object-cover"
          />
        </div>
      )}
      <CardHeader className="pb-3">
        <div className="flex items-start justify-between">
          <div className="flex items-center space-x-2">
            <Avatar className="h-8 w-8">
              <AvatarImage src={`https://api.dicebear.com/7.x/initials/svg?seed=${post.author}`} />
              <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor(post.userType)} text-white text-xs`}>
                {post.author.split(' ').map((n: string) => n[0]).join('')}
              </AvatarFallback>
            </Avatar>
            <div>
              <p className="text-sm font-medium text-slate-900">{post.author}</p>
              <p className="text-xs text-slate-500">{new Date(post.createdAt).toLocaleDateString()}</p>
            </div>
          </div>
          <Badge className={`text-xs ${getPostTypeColor(post.type)}`}>
            <div className="flex items-center space-x-1">
              {getPostTypeIcon(post.type)}
              <span className="capitalize">{post.type}</span>
            </div>
          </Badge>
        </div>
      </CardHeader>
      <CardContent className="pt-0">
        <h3 className="font-semibold text-slate-900 mb-2 line-clamp-2">{post.title}</h3>
        
        {post.tags && post.tags.length > 0 && (
          <div className="flex flex-wrap gap-1 mb-3">
            {post.tags.slice(0, 3).map((tag: string, index: number) => (
              <Badge key={index} variant="outline" className="text-xs">
                #{tag}
              </Badge>
            ))}
          </div>
        )}

        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-4 text-sm text-slate-600">
            <div className="flex items-center space-x-1">
              <Heart size={14} />
              <span>{post.likes}</span>
            </div>
            <div className="flex items-center space-x-1">
              <MessageCircle size={14} />
              <span>{post.comments}</span>
            </div>
          </div>
          <div className="flex items-center space-x-2">
            <Button variant="ghost" size="icon" className="h-8 w-8">
              <Share size={14} />
            </Button>
            <Button variant="ghost" size="icon" className="h-8 w-8">
              <Bookmark size={14} />
            </Button>
          </div>
        </div>
      </CardContent>
    </Card>
  );

  return (
    <DashboardLayout>
      <div className="max-w-6xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
          <div>
            <h1 className="text-3xl font-bold text-slate-900">Explore</h1>
            <p className="text-slate-600">Discover posts, events, jobs, and more from the community</p>
          </div>
        </div>

        {/* Search and Filters */}
        <Card>
          <CardContent className="p-6">
            <div className="flex flex-col sm:flex-row gap-4">
              <div className="flex-1">
                <div className="relative">
                  <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-slate-400" size={20} />
                  <Input
                    type="text"
                    placeholder="Search posts, events, jobs..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    className="pl-10"
                    data-testid="explore-search"
                  />
                </div>
              </div>
              <div className="flex gap-2">
                <Select value={selectedCategory} onValueChange={setSelectedCategory}>
                  <SelectTrigger className="w-40" data-testid="category-filter">
                    <SelectValue placeholder="Category" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="all">All Categories</SelectItem>
                    <SelectItem value="academic">Academic</SelectItem>
                    <SelectItem value="career">Career</SelectItem>
                    <SelectItem value="social">Social</SelectItem>
                    <SelectItem value="technical">Technical</SelectItem>
                  </SelectContent>
                </Select>
                <Select value={selectedType} onValueChange={setSelectedType}>
                  <SelectTrigger className="w-32" data-testid="type-filter">
                    <SelectValue placeholder="Type" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="all">All Types</SelectItem>
                    <SelectItem value="job">Jobs</SelectItem>
                    <SelectItem value="event">Events</SelectItem>
                    <SelectItem value="question">Questions</SelectItem>
                    <SelectItem value="general">General</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>
          </CardContent>
        </Card>

        {/* Content Tabs */}
        <Tabs defaultValue="trending" className="w-full">
          <TabsList className="grid w-full grid-cols-4">
            <TabsTrigger value="trending" data-testid="tab-trending">Trending</TabsTrigger>
            <TabsTrigger value="recent" data-testid="tab-recent">Recent</TabsTrigger>
            <TabsTrigger value="events" data-testid="tab-events">Events</TabsTrigger>
            <TabsTrigger value="jobs" data-testid="tab-jobs">Jobs</TabsTrigger>
          </TabsList>

          <TabsContent value="trending" className="mt-6">
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
              {exploreData.trending.map((post) => (
                <PostCard key={post.id} post={post} />
              ))}
            </div>
          </TabsContent>

          <TabsContent value="recent" className="mt-6">
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
              {exploreData.recent.map((post) => (
                <PostCard key={post.id} post={post} />
              ))}
            </div>
          </TabsContent>

          <TabsContent value="events" className="mt-6">
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
              {exploreData.trending.filter(post => post.type === 'event').map((post) => (
                <PostCard key={post.id} post={post} />
              ))}
            </div>
          </TabsContent>

          <TabsContent value="jobs" className="mt-6">
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
              {exploreData.trending.filter(post => post.type === 'job').map((post) => (
                <PostCard key={post.id} post={post} />
              ))}
            </div>
          </TabsContent>
        </Tabs>

        {/* Suggested Topics */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center space-x-2">
              <Filter size={20} />
              <span>Trending Topics</span>
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="flex flex-wrap gap-2">
              {['software-engineering', 'internships', 'career-advice', 'machine-learning', 'networking', 'interviews', 'placement', 'startup'].map((topic) => (
                <Badge key={topic} variant="secondary" className="cursor-pointer hover:bg-slate-200">
                  #{topic}
                </Badge>
              ))}
            </div>
          </CardContent>
        </Card>
      </div>
    </DashboardLayout>
  );
};

export default ExplorePage;