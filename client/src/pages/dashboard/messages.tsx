import React, { useState } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { useAuth } from '@/hooks/use-auth';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar';
import { Badge } from '@/components/ui/badge';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Separator } from '@/components/ui/separator';
import { 
  Send, 
  Search, 
  MoreVertical,
  Phone,
  Video,
  Info,
  MessageCircle,
  Users
} from 'lucide-react';
import { queryClient, apiRequest } from '@/lib/queryClient';
import { useToast } from '@/hooks/use-toast';
import DashboardLayout from '@/components/dashboard/layout';

interface Conversation {
  id: string;
  participantId: string;
  participantName: string;
  participantType: string;
  lastMessage: string;
  lastMessageTime: string;
  unreadCount: number;
  isOnline: boolean;
}

interface Message {
  id: string;
  senderId: string;
  receiverId: string;
  content: string;
  createdAt: string;
  read: boolean;
}

const MessagesPage: React.FC = () => {
  const { user } = useAuth();
  const { toast } = useToast();
  const [selectedConversation, setSelectedConversation] = useState<string | null>(null);
  const [messageText, setMessageText] = useState('');
  const [searchQuery, setSearchQuery] = useState('');

  // Mock data for conversations
  const mockConversations: Conversation[] = [
    {
      id: '1',
      participantId: 'alumni1',
      participantName: 'Rajesh Kumar',
      participantType: 'alumni',
      lastMessage: 'Thanks for the great question! I\'d be happy to help you with interview preparation.',
      lastMessageTime: '2024-01-15T10:30:00Z',
      unreadCount: 2,
      isOnline: true
    },
    {
      id: '2',
      participantId: 'student1',
      participantName: 'Priya Sharma',
      participantType: 'student',
      lastMessage: 'Could you review my resume when you have time?',
      lastMessageTime: '2024-01-15T09:15:00Z',
      unreadCount: 0,
      isOnline: false
    },
    {
      id: '3',
      participantId: 'faculty1',
      participantName: 'Dr. Meera Patel',
      participantType: 'faculty',
      lastMessage: 'The project proposal looks good. Let\'s discuss the timeline.',
      lastMessageTime: '2024-01-14T16:45:00Z',
      unreadCount: 1,
      isOnline: true
    }
  ];

  // Mock messages for selected conversation
  const mockMessages: { [key: string]: Message[] } = {
    '1': [
      {
        id: '1',
        senderId: 'alumni1',
        receiverId: user?.id || '',
        content: 'Hi! I saw your question about technical interviews. I\'d be happy to help!',
        createdAt: '2024-01-15T10:00:00Z',
        read: true
      },
      {
        id: '2',
        senderId: user?.id || '',
        receiverId: 'alumni1',
        content: 'Thank you so much! I\'m particularly struggling with system design questions.',
        createdAt: '2024-01-15T10:15:00Z',
        read: true
      },
      {
        id: '3',
        senderId: 'alumni1',
        receiverId: user?.id || '',
        content: 'Thanks for the great question! I\'d be happy to help you with interview preparation.',
        createdAt: '2024-01-15T10:30:00Z',
        read: false
      }
    ],
    '2': [
      {
        id: '4',
        senderId: 'student1',
        receiverId: user?.id || '',
        content: 'Hi! I\'m also preparing for placements. Could you review my resume when you have time?',
        createdAt: '2024-01-15T09:15:00Z',
        read: true
      }
    ],
    '3': [
      {
        id: '5',
        senderId: 'faculty1',
        receiverId: user?.id || '',
        content: 'I reviewed your project proposal. It looks comprehensive!',
        createdAt: '2024-01-14T16:30:00Z',
        read: true
      },
      {
        id: '6',
        senderId: 'faculty1',
        receiverId: user?.id || '',
        content: 'The project proposal looks good. Let\'s discuss the timeline.',
        createdAt: '2024-01-14T16:45:00Z',
        read: false
      }
    ]
  };

  // Send message mutation
  const sendMessageMutation = useMutation({
    mutationFn: async ({ receiverId, content }: { receiverId: string; content: string }) => {
      return apiRequest('POST', '/api/messages', { receiverId, content });
    },
    onSuccess: () => {
      setMessageText('');
      queryClient.invalidateQueries({ queryKey: ['/api/messages'] });
      toast({
        title: "Success",
        description: "Message sent successfully",
      });
    },
    onError: () => {
      toast({
        title: "Error",
        description: "Failed to send message",
        variant: "destructive",
      });
    }
  });

  const handleSendMessage = () => {
    if (!messageText.trim() || !selectedConversation) return;
    
    const conversation = mockConversations.find(c => c.id === selectedConversation);
    if (conversation) {
      sendMessageMutation.mutate({
        receiverId: conversation.participantId,
        content: messageText.trim()
      });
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
      return 'now';
    } else if (diffInHours < 24) {
      return `${Math.floor(diffInHours)}h`;
    } else {
      return date.toLocaleDateString();
    }
  };

  const selectedConversationData = mockConversations.find(c => c.id === selectedConversation);
  const conversationMessages = selectedConversation ? mockMessages[selectedConversation] || [] : [];

  const filteredConversations = mockConversations.filter(conversation =>
    conversation.participantName.toLowerCase().includes(searchQuery.toLowerCase())
  );

  return (
    <DashboardLayout>
      <div className="max-w-7xl mx-auto h-[calc(100vh-8rem)]">
        <Card className="h-full">
          <div className="flex h-full">
            {/* Conversations List */}
            <div className="w-1/3 border-r border-slate-200 flex flex-col">
              <CardHeader className="pb-4">
                <CardTitle className="flex items-center space-x-2">
                  <MessageCircle size={20} />
                  <span>Messages</span>
                </CardTitle>
                <div className="relative">
                  <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-slate-400" size={16} />
                  <Input
                    type="text"
                    placeholder="Search conversations..."
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    className="pl-9 text-sm"
                    data-testid="search-conversations"
                  />
                </div>
              </CardHeader>
              
              <ScrollArea className="flex-1">
                <div className="space-y-1 p-4 pt-0">
                  {filteredConversations.map((conversation) => (
                    <div
                      key={conversation.id}
                      onClick={() => setSelectedConversation(conversation.id)}
                      className={`p-3 rounded-lg cursor-pointer transition-colors ${
                        selectedConversation === conversation.id
                          ? 'bg-blue-50 border border-blue-200'
                          : 'hover:bg-slate-50'
                      }`}
                      data-testid={`conversation-${conversation.id}`}
                    >
                      <div className="flex items-start space-x-3">
                        <div className="relative">
                          <Avatar className="h-12 w-12">
                            <AvatarImage src={`https://api.dicebear.com/7.x/initials/svg?seed=${conversation.participantName}`} />
                            <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor(conversation.participantType)} text-white`}>
                              {conversation.participantName.split(' ').map(n => n[0]).join('')}
                            </AvatarFallback>
                          </Avatar>
                          {conversation.isOnline && (
                            <div className="absolute bottom-0 right-0 w-3 h-3 bg-green-500 border-2 border-white rounded-full"></div>
                          )}
                        </div>
                        
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center justify-between mb-1">
                            <h3 className="font-semibold text-slate-900 truncate text-sm">
                              {conversation.participantName}
                            </h3>
                            <span className="text-xs text-slate-500">
                              {formatTime(conversation.lastMessageTime)}
                            </span>
                          </div>
                          
                          <div className="flex items-center justify-between">
                            <p className="text-sm text-slate-600 truncate">
                              {conversation.lastMessage}
                            </p>
                            {conversation.unreadCount > 0 && (
                              <Badge className="bg-blue-600 text-white text-xs px-2 py-1 rounded-full ml-2">
                                {conversation.unreadCount}
                              </Badge>
                            )}
                          </div>
                          
                          <Badge variant="secondary" className="text-xs mt-1">
                            {conversation.participantType === 'faculty' ? 'Faculty' : conversation.participantType}
                          </Badge>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </ScrollArea>
            </div>

            {/* Chat Area */}
            <div className="flex-1 flex flex-col">
              {selectedConversationData ? (
                <>
                  {/* Chat Header */}
                  <div className="p-4 border-b border-slate-200">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center space-x-3">
                        <Avatar className="h-10 w-10">
                          <AvatarImage src={`https://api.dicebear.com/7.x/initials/svg?seed=${selectedConversationData.participantName}`} />
                          <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor(selectedConversationData.participantType)} text-white`}>
                            {selectedConversationData.participantName.split(' ').map(n => n[0]).join('')}
                          </AvatarFallback>
                        </Avatar>
                        <div>
                          <h3 className="font-semibold text-slate-900">
                            {selectedConversationData.participantName}
                          </h3>
                          <p className="text-sm text-slate-600">
                            {selectedConversationData.isOnline ? 'Online' : 'Offline'} • {selectedConversationData.participantType}
                          </p>
                        </div>
                      </div>
                      
                      <div className="flex items-center space-x-2">
                        <Button variant="ghost" size="icon">
                          <Phone size={18} />
                        </Button>
                        <Button variant="ghost" size="icon">
                          <Video size={18} />
                        </Button>
                        <Button variant="ghost" size="icon">
                          <Info size={18} />
                        </Button>
                        <Button variant="ghost" size="icon">
                          <MoreVertical size={18} />
                        </Button>
                      </div>
                    </div>
                  </div>

                  {/* Messages */}
                  <ScrollArea className="flex-1 p-4">
                    <div className="space-y-4">
                      {conversationMessages.map((message) => {
                        const isMyMessage = message.senderId === user?.id;
                        
                        return (
                          <div
                            key={message.id}
                            className={`flex ${isMyMessage ? 'justify-end' : 'justify-start'}`}
                          >
                            <div className={`max-w-xs lg:max-w-md ${isMyMessage ? 'order-2' : 'order-1'}`}>
                              {!isMyMessage && (
                                <Avatar className="h-6 w-6 mb-1">
                                  <AvatarImage src={`https://api.dicebear.com/7.x/initials/svg?seed=${selectedConversationData.participantName}`} />
                                  <AvatarFallback className={`bg-gradient-to-r ${getUserTypeColor(selectedConversationData.participantType)} text-white text-xs`}>
                                    {selectedConversationData.participantName.split(' ').map(n => n[0]).join('')}
                                  </AvatarFallback>
                                </Avatar>
                              )}
                              
                              <div
                                className={`px-4 py-2 rounded-2xl ${
                                  isMyMessage
                                    ? 'bg-blue-600 text-white'
                                    : 'bg-slate-100 text-slate-900'
                                }`}
                              >
                                <p className="text-sm">{message.content}</p>
                              </div>
                              
                              <p className={`text-xs text-slate-500 mt-1 ${isMyMessage ? 'text-right' : 'text-left'}`}>
                                {formatTime(message.createdAt)}
                                {isMyMessage && message.read && ' • Read'}
                              </p>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </ScrollArea>

                  {/* Message Input */}
                  <div className="p-4 border-t border-slate-200">
                    <div className="flex space-x-2">
                      <Input
                        type="text"
                        placeholder="Type a message..."
                        value={messageText}
                        onChange={(e) => setMessageText(e.target.value)}
                        onKeyPress={(e) => e.key === 'Enter' && handleSendMessage()}
                        className="flex-1"
                        data-testid="message-input"
                      />
                      <Button
                        onClick={handleSendMessage}
                        disabled={!messageText.trim() || sendMessageMutation.isPending}
                        className="bg-blue-600 hover:bg-blue-700"
                        data-testid="send-message"
                      >
                        <Send size={16} />
                      </Button>
                    </div>
                  </div>
                </>
              ) : (
                /* No Conversation Selected */
                <div className="flex-1 flex items-center justify-center">
                  <div className="text-center">
                    <MessageCircle className="mx-auto h-16 w-16 text-slate-400 mb-4" />
                    <h3 className="text-lg font-semibold text-slate-900 mb-2">Select a conversation</h3>
                    <p className="text-slate-600">
                      Choose a conversation from the sidebar to start messaging.
                    </p>
                  </div>
                </div>
              )}
            </div>
          </div>
        </Card>
      </div>
    </DashboardLayout>
  );
};

export default MessagesPage;