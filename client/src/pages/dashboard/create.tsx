import React, { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { useForm } from 'react-hook-form';
import { zodResolver } from '@hookform/resolvers/zod';
import { z } from 'zod';
import { useAuth } from '@/hooks/use-auth';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Textarea } from '@/components/ui/textarea';
import { Label } from '@/components/ui/label';
import { Badge } from '@/components/ui/badge';
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select';
import { 
  PlusCircle,
  X,
  FileText,
  Briefcase,
  Calendar,
  MessageCircle,
  Image as ImageIcon,
  Video,
  MapPin,
  Clock,
  DollarSign,
  Users
} from 'lucide-react';
import { queryClient, apiRequest } from '@/lib/queryClient';
import { useToast } from '@/hooks/use-toast';
import { useLocation } from 'wouter';
import DashboardLayout from '@/components/dashboard/layout';

const createPostSchema = z.object({
  title: z.string().min(5, 'Title must be at least 5 characters'),
  content: z.string().min(10, 'Content must be at least 10 characters'),
  type: z.enum(['general', 'job', 'event', 'question']),
  tags: z.array(z.string()).max(5, 'Maximum 5 tags allowed'),
  // Job-specific fields
  company: z.string().optional(),
  location: z.string().optional(),
  salary: z.string().optional(),
  jobType: z.string().optional(),
  // Event-specific fields
  eventDate: z.string().optional(),
  eventLocation: z.string().optional(),
  eventCapacity: z.string().optional(),
});

type CreatePostData = z.infer<typeof createPostSchema>;

const CreatePostPage: React.FC = () => {
  const { user } = useAuth();
  const { toast } = useToast();
  const [, setLocation] = useLocation();
  const [currentTag, setCurrentTag] = useState('');
  const [selectedType, setSelectedType] = useState<'general' | 'job' | 'event' | 'question'>('general');

  const form = useForm<CreatePostData>({
    resolver: zodResolver(createPostSchema),
    defaultValues: {
      title: '',
      content: '',
      type: 'general',
      tags: [],
      company: '',
      location: '',
      salary: '',
      jobType: '',
      eventDate: '',
      eventLocation: '',
      eventCapacity: '',
    }
  });

  // Redirect if user cannot create posts
  React.useEffect(() => {
    if (user && user.userType === 'student') {
      setLocation('/dashboard/home');
      toast({
        title: "Access Denied",
        description: "Students cannot create posts",
        variant: "destructive",
      });
    }
  }, [user, setLocation, toast]);

  const createPostMutation = useMutation({
    mutationFn: async (data: CreatePostData) => {
      return apiRequest('POST', '/api/posts', data);
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['/api/posts'] });
      toast({
        title: "Success",
        description: "Post created successfully!",
      });
      setLocation('/dashboard/home');
    },
    onError: () => {
      toast({
        title: "Error",
        description: "Failed to create post",
        variant: "destructive",
      });
    }
  });

  const handleSubmit = (data: CreatePostData) => {
    createPostMutation.mutate(data);
  };

  const addTag = () => {
    const tag = currentTag.trim().toLowerCase();
    if (tag && !form.getValues('tags').includes(tag) && form.getValues('tags').length < 5) {
      form.setValue('tags', [...form.getValues('tags'), tag]);
      setCurrentTag('');
    }
  };

  const removeTag = (tagToRemove: string) => {
    form.setValue('tags', form.getValues('tags').filter(tag => tag !== tagToRemove));
  };

  const handleTypeChange = (type: 'general' | 'job' | 'event' | 'question') => {
    setSelectedType(type);
    form.setValue('type', type);
  };

  const getPostTypeIcon = (type: string) => {
    switch (type) {
      case 'job': return <Briefcase size={20} />;
      case 'event': return <Calendar size={20} />;
      case 'question': return <MessageCircle size={20} />;
      default: return <FileText size={20} />;
    }
  };

  const getPostTypeColor = (type: string) => {
    switch (type) {
      case 'job': return 'bg-blue-100 text-blue-800 border-blue-200';
      case 'event': return 'bg-green-100 text-green-800 border-green-200';
      case 'question': return 'bg-orange-100 text-orange-800 border-orange-200';
      default: return 'bg-slate-100 text-slate-800 border-slate-200';
    }
  };

  if (user?.userType === 'student') {
    return null;
  }

  return (
    <DashboardLayout>
      <div className="max-w-4xl mx-auto space-y-6">
        {/* Header */}
        <div>
          <h1 className="text-3xl font-bold text-slate-900">Create Post</h1>
          <p className="text-slate-600">Share knowledge, opportunities, and events with the community</p>
        </div>

        <form onSubmit={form.handleSubmit(handleSubmit)} className="space-y-6">
          {/* Post Type Selection */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center space-x-2">
                <PlusCircle size={20} />
                <span>What would you like to share?</span>
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                {[
                  { type: 'general', label: 'General Post', description: 'Share thoughts, insights, or general content' },
                  { type: 'job', label: 'Job Posting', description: 'Post job opportunities and internships' },
                  { type: 'event', label: 'Event', description: 'Announce workshops, seminars, or meetups' },
                  { type: 'question', label: 'Discussion', description: 'Start a discussion or ask for advice' }
                ].map((item) => (
                  <div
                    key={item.type}
                    onClick={() => handleTypeChange(item.type as any)}
                    className={`p-4 rounded-lg border-2 cursor-pointer transition-all ${
                      selectedType === item.type
                        ? getPostTypeColor(item.type)
                        : 'border-slate-200 hover:border-slate-300'
                    }`}
                    data-testid={`post-type-${item.type}`}
                  >
                    <div className="flex flex-col items-center text-center space-y-2">
                      {getPostTypeIcon(item.type)}
                      <h3 className="font-semibold">{item.label}</h3>
                      <p className="text-xs text-slate-600">{item.description}</p>
                    </div>
                  </div>
                ))}
              </div>
            </CardContent>
          </Card>

          {/* Basic Post Details */}
          <Card>
            <CardHeader>
              <CardTitle>Post Details</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div>
                <Label htmlFor="title">Title *</Label>
                <Input
                  id="title"
                  {...form.register('title')}
                  placeholder={
                    selectedType === 'job' ? 'Software Engineer - Google' :
                    selectedType === 'event' ? 'Tech Talk: AI in Industry' :
                    selectedType === 'question' ? 'How to prepare for technical interviews?' :
                    'Share your thoughts...'
                  }
                  className="mt-2"
                  data-testid="post-title"
                />
                {form.formState.errors.title && (
                  <p className="text-red-500 text-sm mt-1">{form.formState.errors.title.message}</p>
                )}
              </div>

              <div>
                <Label htmlFor="content">Content *</Label>
                <Textarea
                  id="content"
                  {...form.register('content')}
                  placeholder={
                    selectedType === 'job' ? 'Describe the role, requirements, and benefits...' :
                    selectedType === 'event' ? 'Event details, agenda, and what attendees can expect...' :
                    selectedType === 'question' ? 'Describe your question or topic for discussion...' :
                    'Share your thoughts, experiences, or insights...'
                  }
                  rows={6}
                  className="mt-2"
                  data-testid="post-content"
                />
                {form.formState.errors.content && (
                  <p className="text-red-500 text-sm mt-1">{form.formState.errors.content.message}</p>
                )}
              </div>

              {/* Tags */}
              <div>
                <Label>Tags (Optional)</Label>
                <div className="mt-2 space-y-2">
                  <div className="flex space-x-2">
                    <Input
                      value={currentTag}
                      onChange={(e) => setCurrentTag(e.target.value)}
                      placeholder="Add a tag..."
                      onKeyPress={(e) => e.key === 'Enter' && (e.preventDefault(), addTag())}
                      data-testid="tag-input"
                    />
                    <Button
                      type="button"
                      onClick={addTag}
                      disabled={!currentTag.trim() || form.getValues('tags').length >= 5}
                    >
                      Add
                    </Button>
                  </div>
                  {form.getValues('tags').length > 0 && (
                    <div className="flex flex-wrap gap-2">
                      {form.getValues('tags').map((tag) => (
                        <Badge key={tag} variant="secondary" className="flex items-center space-x-1">
                          <span>#{tag}</span>
                          <button
                            type="button"
                            onClick={() => removeTag(tag)}
                            className="ml-1 hover:text-red-600"
                          >
                            <X size={12} />
                          </button>
                        </Badge>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </CardContent>
          </Card>

          {/* Job-specific fields */}
          {selectedType === 'job' && (
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center space-x-2">
                  <Briefcase size={20} />
                  <span>Job Details</span>
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <Label htmlFor="company">Company</Label>
                    <Input
                      id="company"
                      {...form.register('company')}
                      placeholder="Google, Microsoft, etc."
                      className="mt-2"
                      data-testid="job-company"
                    />
                  </div>
                  <div>
                    <Label htmlFor="location">Location</Label>
                    <Input
                      id="location"
                      {...form.register('location')}
                      placeholder="Bangalore, Remote, etc."
                      className="mt-2"
                      data-testid="job-location"
                    />
                  </div>
                </div>
                
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <Label htmlFor="salary">Salary Range</Label>
                    <Input
                      id="salary"
                      {...form.register('salary')}
                      placeholder="₹10-15 LPA"
                      className="mt-2"
                      data-testid="job-salary"
                    />
                  </div>
                  <div>
                    <Label htmlFor="jobType">Job Type</Label>
                    <Select onValueChange={(value) => form.setValue('jobType', value)}>
                      <SelectTrigger className="mt-2" data-testid="job-type">
                        <SelectValue placeholder="Select job type" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="full-time">Full Time</SelectItem>
                        <SelectItem value="part-time">Part Time</SelectItem>
                        <SelectItem value="internship">Internship</SelectItem>
                        <SelectItem value="contract">Contract</SelectItem>
                        <SelectItem value="remote">Remote</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                </div>
              </CardContent>
            </Card>
          )}

          {/* Event-specific fields */}
          {selectedType === 'event' && (
            <Card>
              <CardHeader>
                <CardTitle className="flex items-center space-x-2">
                  <Calendar size={20} />
                  <span>Event Details</span>
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div>
                    <Label htmlFor="eventDate">Event Date & Time</Label>
                    <Input
                      id="eventDate"
                      type="datetime-local"
                      {...form.register('eventDate')}
                      className="mt-2"
                      data-testid="event-date"
                    />
                  </div>
                  <div>
                    <Label htmlFor="eventLocation">Event Location</Label>
                    <Input
                      id="eventLocation"
                      {...form.register('eventLocation')}
                      placeholder="Auditorium, Online, etc."
                      className="mt-2"
                      data-testid="event-location"
                    />
                  </div>
                </div>
                
                <div>
                  <Label htmlFor="eventCapacity">Maximum Attendees (Optional)</Label>
                  <Input
                    id="eventCapacity"
                    type="number"
                    {...form.register('eventCapacity')}
                    placeholder="100"
                    className="mt-2"
                    data-testid="event-capacity"
                  />
                </div>
              </CardContent>
            </Card>
          )}

          {/* Action Buttons */}
          <div className="flex justify-between">
            <Button
              type="button"
              variant="outline"
              onClick={() => setLocation('/dashboard/home')}
              data-testid="cancel-post"
            >
              Cancel
            </Button>
            <Button
              type="submit"
              disabled={createPostMutation.isPending}
              className="bg-gradient-to-r from-blue-600 to-green-600 text-white hover:from-blue-700 hover:to-green-700"
              data-testid="submit-post"
            >
              {createPostMutation.isPending ? 'Publishing...' : 'Publish Post'}
            </Button>
          </div>
        </form>
      </div>
    </DashboardLayout>
  );
};

export default CreatePostPage;